"""Interface Gradio : entités surlignées, type de document et tableau des entités.

Utilisation :
    python app.py                    # classifieur B (entités seules)
    python app.py --classifier D     # classifieur D (entités + texte), le plus robuste
    python app.py --share            # lien public temporaire
"""
import argparse
from pathlib import Path

import pandas as pd

from nlp_document.classifier import CONFIG_NAMES, load_classifiers
from nlp_document.manual import load_manual
from nlp_document.ner import NerModel
from nlp_document.pipeline import analyse_document
from nlp_document.reporting import COLORS


def build_demo(ner, model, classifier_key):
    import gradio as gr

    def run(text):
        res = analyse_document(text, ner, model)
        hl, pos = [], 0
        for s in res["entities"]:
            if s["start"] > pos:
                hl.append((text[pos:s["start"]], None))
            hl.append((s["text"], s["type"]))
            pos = s["end"]
        hl.append((text[pos:], None))
        table = pd.DataFrame([(s["type"], s["text"]) for s in res["entities"]], columns=["Type", "Entité"])
        return hl, res["probas"], table

    examples = {}
    for d in load_manual()[1]:
        examples.setdefault(d["type"], d["text"])

    return gr.Interface(
        fn=run,
        inputs=gr.Textbox(lines=12, label="Collez un document (contrat, facture, rapport, article)"),
        outputs=[gr.HighlightedText(label="Entités détectées", color_map=COLORS),
                 gr.Label(label="Type de document", num_top_classes=4),
                 gr.Dataframe(label="Entités extraites")],
        examples=[[t] for t in examples.values()],
        title="Extraction d'entités + classification de documents",
        description=(f"NER : CamemBERT fine-tuné (DATE, ORG, MONTANT, PER) · "
                     f"Classification : {classifier_key} ({CONFIG_NAMES[classifier_key]})"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", default="models")
    parser.add_argument("--classifier", default="B", choices=list(CONFIG_NAMES))
    parser.add_argument("--share", action="store_true", help="crée un lien public temporaire")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    ner = NerModel.load(str(models_dir / "ner"))
    model = load_classifiers(models_dir / "classifiers.joblib")[args.classifier]
    build_demo(ner, model, args.classifier).launch(share=args.share)


if __name__ == "__main__":
    main()
