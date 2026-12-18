from nlp_document.manual import load_manual, parse_annotated, split_sentences, to_bio_sentences


def test_corpus_size_and_balance():
    dev, test = load_manual()
    assert len(dev) == 12 and len(test) == 28
    for docs, n in [(dev, 3), (test, 7)]:
        counts = {}
        for d in docs:
            counts[d["type"]] = counts.get(d["type"], 0) + 1
        assert set(counts.values()) == {n}


def test_every_annotated_entity_starts_a_bio_span():
    dev, test = load_manual()
    for d in dev + test:
        n_b = sum(t.startswith("B-") for s in d["sentences"] for t in s["tags"])
        assert n_b == len(d["spans"]), d["text"][:50]


def test_parse_annotated():
    text, spans = parse_annotated("Payé [[120 €|MONTANT]] à [[Atlas SA|ORG]].")
    assert text == "Payé 120 € à Atlas SA."
    assert [text[a:b] for a, b, _ in spans] == ["120 €", "Atlas SA"]


def test_split_sentences_keeps_initials():
    text = "Signé par M. Driss Kabbaj. Le contrat débute en 2026."
    parts = [text[a:b] for a, b in split_sentences(text)]
    assert parts == ["Signé par M. Driss Kabbaj.", "Le contrat débute en 2026."]


def test_to_bio_sentences():
    text, spans = parse_annotated("Client : [[Mme Sara Tazi|PER]]")
    s = to_bio_sentences(text, spans)[0]
    assert s["tags"] == ["O", "O", "B-PER", "I-PER", "I-PER"]
