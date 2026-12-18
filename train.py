"""Entraîne le modèle final : CamemBERT NER-mix (synthétique + WikiANN) et les 4 classifieurs.

Utilisation :
    python train.py                     # NER (GPU conseillé) + classifieurs
    python train.py --classifiers-only  # classifieurs seulement (rapide, sans GPU)

Ce script reproduit la configuration retenue dans le notebook (NER-mix, graine 44).
Il ne refait pas la comparaison des 6 modèles (2 configurations × 3 graines) :
pour cela, exécuter le notebook complet.
"""
import argparse
from pathlib import Path

from nlp_document.classifier import save_classifiers, train_classifiers
from nlp_document.synthetic import build_synthetic_splits, sentences_of


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--synthetic-only", action="store_true", help="NER sans WikiANN (configuration NER-synth)")
    parser.add_argument("--classifiers-only", action="store_true", help="n'entraîne pas le NER")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    data = build_synthetic_splits()

    if not args.classifiers_only:
        from nlp_document.ner import load_wikiann, train_ner

        train_sents = sentences_of(data["train"])
        if not args.synthetic_only:
            print("Chargement de WikiANN (fr)…")
            train_sents += load_wikiann()["train"]
        print(f"Fine-tuning de CamemBERT sur {len(train_sents)} phrases (graine {args.seed})…")
        train_ner(train_sents, sentences_of(data["val"]), str(models_dir / "ner"),
                  seed=args.seed, epochs=args.epochs)
        print(f"Modèle NER enregistré dans {models_dir / 'ner'}")

    print("Entraînement des classifieurs A, B, C, D…")
    models = train_classifiers(data["train"])
    save_classifiers(models, models_dir / "classifiers.joblib")
    print(f"Classifieurs enregistrés dans {models_dir / 'classifiers.joblib'}")


if __name__ == "__main__":
    main()
