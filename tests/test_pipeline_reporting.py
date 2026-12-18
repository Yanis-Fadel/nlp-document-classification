from nlp_document.classifier import train_classifiers
from nlp_document.pipeline import analyse_document, extract_spans
from nlp_document.reporting import rapport_page
from nlp_document.synthetic import make_documents


class FakeNer:
    """NER factice : étiquette les nombres comme MONTANT (pas de téléchargement de modèle)."""

    def predict_tags(self, list_of_tokens):
        out = []
        for toks in list_of_tokens:
            tags = []
            for t in toks:
                if t.isdigit() or t in ("€", "MAD"):
                    tags.append("I-MONTANT" if tags and tags[-1].endswith("MONTANT") else "B-MONTANT")
                else:
                    tags.append("O")
            out.append(tags)
        return out


def test_extract_spans_positions():
    text = "Total TTC : 4 800 MAD.\nMerci."
    spans = extract_spans(text, FakeNer())
    assert [s["text"] for s in spans] == ["4 800 MAD"]
    assert text[spans[0]["start"]:spans[0]["end"]] == "4 800 MAD"


def test_analyse_and_report():
    model = train_classifiers(make_documents(30, "train", seed=1))["B"]
    text = "Facture n° 12\nTotal TTC : 4 800 MAD <script>"
    res = analyse_document(text, FakeNer(), model)
    assert abs(sum(res["probas"].values()) - 1) < 1e-6
    page = rapport_page(text, res)
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "MONTANT" in page
