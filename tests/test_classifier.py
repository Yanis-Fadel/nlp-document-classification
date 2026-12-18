import numpy as np
import pytest

from nlp_document.classifier import (doc_entities, ent_tokens, extract_entities, montant_value,
                                     predict_types, train_classifiers)
from nlp_document.manual import load_manual
from nlp_document.synthetic import doc_text, make_documents


def test_extract_entities():
    toks = ["Le", "12", "mars", "2026", ",", "Atlas", "SA"]
    tags = ["O", "B-DATE", "I-DATE", "I-DATE", "O", "B-ORG", "I-ORG"]
    assert extract_entities(toks, tags) == [("DATE", "12 mars 2026"), ("ORG", "Atlas SA")]


@pytest.mark.parametrize("txt,value", [
    ("12 500 , 00 €", 12500.0),
    ("1 , 5 million de dirhams", 1_500_000.0),
    ("27 , 4 millions de dirhams", 27_400_000.0),
    ("2 , 3 milliards de DH", 2_300_000_000.0),
    ("deux mille euros", 0.0),
])
def test_montant_value(txt, value):
    assert montant_value(txt) == pytest.approx(value)


def test_ent_tokens_magnitude():
    assert "MONTANT__mag9" in ent_tokens([("MONTANT", "320 millions de dirhams")]).split()


@pytest.fixture(scope="module")
def models():
    return train_classifiers(make_documents(60, "train", seed=1))


def test_classifiers_learn_on_synthetic_data(models):
    test = make_documents(20, "test", seed=3)
    y = np.array([d["type"] for d in test])
    ents, texts = [doc_entities(d) for d in test], [doc_text(d) for d in test]
    for key in "BCD":
        assert (predict_types(models[key], ents, texts) == y).mean() > 0.85, key


def test_classifiers_run_on_manual_documents(models):
    _, test = load_manual()
    pred = predict_types(models["D"], [doc_entities(d) for d in test], [doc_text(d) for d in test])
    assert len(pred) == 28
