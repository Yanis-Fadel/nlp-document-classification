from nlp_document.synthetic import (DOC_TYPES, LABELS, POOLS, build_synthetic_splits,
                                    make_documents, sentences_of, tokenize)


def test_pools_are_disjoint():
    for name, pool in POOLS.items():
        assert not set(pool["train"]) & set(pool["test"]), name


def test_bio_tags_are_valid():
    for s in sentences_of(make_documents(20, "train", seed=0)):
        assert len(s["tokens"]) == len(s["tags"])
        prev = "O"
        for tag in s["tags"]:
            assert tag in LABELS
            if tag.startswith("I-"):
                assert prev[2:] == tag[2:], (s["tokens"], s["tags"])
            prev = tag


def test_generation_is_reproducible():
    a = make_documents(5, "train", seed=7)
    b = make_documents(5, "train", seed=7)
    assert a == b


def test_split_sizes():
    data = build_synthetic_splits()
    assert {k: len(v) for k, v in data.items()} == {"train": 1000, "val": 160, "test": 300}
    assert {d["type"] for d in data["test"]} == set(DOC_TYPES)
    assert len(sentences_of(data["train"])) == 7715


def test_tokenize():
    assert tokenize("Total : 12 500,00 €.") == ["Total", ":", "12", "500", ",", "00", "€", "."]
    assert tokenize("l'Éditeur") == ["l'Éditeur"]
