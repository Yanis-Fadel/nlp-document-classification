"""Reconnaissance d'entités nommées avec CamemBERT (Hugging Face Transformers).

Les imports de ``torch``, ``transformers`` et ``datasets`` sont faits à l'intérieur
des fonctions : le reste du paquet (données, classification, rapports) reste
utilisable et testable sans ces dépendances.
"""
import random

from .synthetic import LABELS

MODEL_NAME = "almanach/camembert-base"
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def load_wikiann(n_train=6000, n_val=1000, n_test=2000, seed=42):
    """Échantillons de WikiANN (fr) convertis au schéma du projet : PER et ORG gardés, LOC → O."""
    from datasets import load_dataset

    ds = load_dataset("unimelb-nlp/wikiann", "fr")
    try:
        names = ds["train"].features["ner_tags"].feature.names
    except AttributeError:
        names = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]

    def conv(ex):
        return {"tokens": list(ex["tokens"]),
                "tags": ["O" if names[t].endswith("LOC") else names[t] for t in ex["ner_tags"]]}

    def sample(split, n):
        return [conv(ex) for ex in ds[split].shuffle(seed=seed).select(range(n))]

    return {"train": sample("train", n_train), "val": sample("validation", n_val), "test": sample("test", n_test)}


def _encode_fn(tokenizer, max_length=128):
    """Tokenise des phrases pré-découpées et aligne les étiquettes sur le premier sous-mot."""
    def encode(batch):
        enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
        all_labels = []
        for i, tags in enumerate(batch["tags"]):
            prev, labels = None, []
            for w in enc.word_ids(batch_index=i):
                labels.append(-100 if w is None or w == prev else LABEL2ID[tags[w]])
                prev = w
            all_labels.append(labels)
        enc["labels"] = all_labels
        return enc
    return encode


def train_ner(train_sents, val_sents, output_dir, seed=44, epochs=3, learning_rate=5e-5,
              batch_size=16, model_name=MODEL_NAME):
    """Fine-tune CamemBERT, sauvegarde le modèle dans ``output_dir`` et renvoie un :class:`NerModel`."""
    import torch
    from datasets import Dataset
    from seqeval.metrics import f1_score
    from transformers import (AutoModelForTokenClassification, AutoTokenizer,
                              DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed)

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encode = _encode_fn(tokenizer)
    train_sents = list(train_sents)
    random.Random(seed).shuffle(train_sents)
    ds_train = Dataset.from_list(train_sents).map(encode, batched=True, remove_columns=["tokens", "tags"])
    ds_val = Dataset.from_list(list(val_sents)).map(encode, batched=True, remove_columns=["tokens", "tags"])

    def compute_metrics(p):
        preds = p.predictions.argmax(-1)
        y_true, y_pred = [], []
        for pr, la in zip(preds, p.label_ids):
            y_true.append([ID2LABEL[l] for l in la if l != -100])
            y_pred.append([ID2LABEL[x] for x, l in zip(pr, la) if l != -100])
        return {"f1_entites": f1_score(y_true, y_pred)}

    model = AutoModelForTokenClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    args = TrainingArguments(
        output_dir=f"{output_dir}_checkpoints", learning_rate=learning_rate, num_train_epochs=epochs,
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=32, weight_decay=0.01,
        eval_strategy="epoch", save_strategy="no", logging_steps=50,
        report_to="none", seed=seed, fp16=torch.cuda.is_available())
    trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                      data_collator=DataCollatorForTokenClassification(tokenizer),
                      compute_metrics=compute_metrics)
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return NerModel(model, tokenizer)


class NerModel:
    """Modèle NER prêt pour l'inférence mot par mot."""

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self.model.eval()

    @classmethod
    def load(cls, path, device=None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForTokenClassification.from_pretrained(path).to(device)
        return cls(model, AutoTokenizer.from_pretrained(path))

    def predict_tags(self, list_of_tokens, batch_size=32):
        """Une étiquette BIO par mot (prédiction du premier sous-mot de chaque mot)."""
        import torch

        id2label = self.model.config.id2label
        out = []
        with torch.no_grad():
            for i in range(0, len(list_of_tokens), batch_size):
                batch = list_of_tokens[i:i + batch_size]
                enc = self.tokenizer(batch, is_split_into_words=True, truncation=True, max_length=256,
                                     padding=True, return_tensors="pt")
                logits = self.model(**{k: v.to(self.model.device) for k, v in enc.items()}).logits
                pred = logits.argmax(-1).cpu().numpy()
                for j, toks in enumerate(batch):
                    tags, seen = ["O"] * len(toks), set()
                    for pos, w in enumerate(enc.word_ids(batch_index=j)):
                        if w is not None and w not in seen:
                            tags[w] = id2label[int(pred[j, pos])]
                            seen.add(w)
                    out.append(tags)
        return out
