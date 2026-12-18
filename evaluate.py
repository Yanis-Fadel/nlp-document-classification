"""Évalue le modèle entraîné : NER (F1 entités) et classification (accuracy, IC 95 %).

Utilisation :
    python evaluate.py              # métriques dans outputs/metrics.json
    python evaluate.py --reports    # + 40 rapports HTML dans outputs/reports/
    python evaluate.py --wikiann    # + F1 sur le test WikiANN (téléchargement)
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from nlp_document.classifier import CONFIG_NAMES, doc_entities, load_classifiers, predict_types
from nlp_document.manual import load_manual
from nlp_document.ner import NerModel
from nlp_document.pipeline import analyse_document
from nlp_document.reporting import rapport_page
from nlp_document.synthetic import build_synthetic_splits, doc_text, sentences_of


def bootstrap_ci(values, B=1000, seed=0):
    """Intervalle de confiance à 95 % de la moyenne, par rééchantillonnage des documents."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    stats = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(B)]
    return [float(x) for x in np.percentile(stats, [2.5, 97.5])]


def per_doc(docs, flat):
    it = iter(flat)
    return [[next(it) for _ in d["sentences"]] for d in docs]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--reports", action="store_true", help="génère un rapport HTML par document manuel")
    parser.add_argument("--classifier", default="B", choices=list(CONFIG_NAMES), help="classifieur des rapports")
    parser.add_argument("--wikiann", action="store_true", help="évalue aussi sur le test WikiANN")
    args = parser.parse_args()

    from seqeval.metrics import classification_report

    models_dir, out_dir = Path(args.models_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ner = NerModel.load(str(models_dir / "ner"))
    classifiers = load_classifiers(models_dir / "classifiers.joblib")
    synth_test = build_synthetic_splits()["test"]
    dev, test = load_manual()
    metrics = {"ner": {}, "classification": {}}

    # --- NER
    sets = {"test_synthetique": synth_test, "dev_manuel": dev, "test_manuel": test}
    preds = {}
    for name, docs in sets.items():
        sents = sentences_of(docs)
        preds[name] = ner.predict_tags([s["tokens"] for s in sents])
        rep = classification_report([s["tags"] for s in sents], preds[name], output_dict=True, zero_division=0)
        metrics["ner"][name] = {k: round(float(v["f1-score"]), 4) for k, v in rep.items()
                                if k in ("DATE", "ORG", "MONTANT", "PER", "micro avg")}
    if args.wikiann:
        from nlp_document.ner import load_wikiann
        wt = load_wikiann()["test"]
        p = ner.predict_tags([s["tokens"] for s in wt])
        p = [[t if t == "O" or t[2:] in ("PER", "ORG") else "O" for t in seq] for seq in p]
        rep = classification_report([s["tags"] for s in wt], p, output_dict=True, zero_division=0)
        metrics["ner"]["test_wikiann"] = round(float(rep["micro avg"]["f1-score"]), 4)

    # --- Classification (entités prédites par le NER)
    for key, model in classifiers.items():
        row = {"description": CONFIG_NAMES[key]}
        for name, docs in sets.items():
            ents = [doc_entities(d, t) for d, t in zip(docs, per_doc(docs, preds[name]))]
            y = [d["type"] for d in docs]
            pred = predict_types(model, ents, [doc_text(d) for d in docs])
            ok = (np.asarray(pred) == np.asarray(y)).astype(float)
            row[name] = {"accuracy": round(float(ok.mean()), 4),
                         "f1_macro": round(float(f1_score(y, pred, average="macro")), 4)}
            if name == "test_manuel":
                row[name]["ic95"] = [round(x, 3) for x in bootstrap_ci(ok)]
        metrics["classification"][key] = row

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # --- Rapports HTML
    if args.reports:
        rep_dir = out_dir / "reports"
        rep_dir.mkdir(exist_ok=True)
        for jeu, docs in [("dev", dev), ("test", test)]:
            for i, d in enumerate(docs, 1):
                res = analyse_document(d["text"], ner, classifiers[args.classifier])
                titre = f"Document {jeu} n° {i} - type attendu : {d['type']}"
                (rep_dir / f"rapport_{jeu}_{i:02d}_{d['type']}.html").write_text(
                    rapport_page(d["text"], res, titre), encoding="utf-8")
        print(f"Rapports HTML écrits dans {rep_dir}")


if __name__ == "__main__":
    main()
