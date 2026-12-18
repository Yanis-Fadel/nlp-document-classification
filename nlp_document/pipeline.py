"""Analyse de bout en bout d'un texte brut : entités puis type de document."""
from .manual import split_sentences
from .synthetic import TOKEN_RE, tokenize


def extract_spans(text, ner):
    """Entités du texte avec leurs positions en caractères.

    ``ner`` est un objet qui possède une méthode ``predict_tags(list_of_tokens)``
    (par exemple :class:`nlp_document.ner.NerModel`).
    """
    spans = []
    for a, b in split_sentences(text):
        ms = list(TOKEN_RE.finditer(text, a, b))
        if not ms:
            continue
        tags = ner.predict_tags([[m.group() for m in ms]])[0]
        cur = None
        for m, tag in zip(ms, tags):
            if tag == "O":
                cur = None
                continue
            p, t = tag.split("-", 1)
            if p == "B" or cur is None or cur["type"] != t:
                cur = {"type": t, "start": m.start(), "end": m.end()}
                spans.append(cur)
            else:
                cur["end"] = m.end()
    for s in spans:
        s["text"] = text[s["start"]:s["end"]]
    return spans


def analyse_document(text, ner, model):
    """Renvoie ``{"entities": [...], "type": str, "probas": {type: proba}}``.

    ``model`` est un couple ``(featurizer, classifieur)`` issu de
    :func:`nlp_document.classifier.train_classifiers`.
    """
    feat, clf = model
    spans = extract_spans(text, ner)
    ents = [(s["type"], " ".join(tokenize(s["text"]))) for s in spans]
    proba = clf.predict_proba(feat.transform([ents], [" ".join(tokenize(text))]))[0]
    ranking = sorted(zip(clf.classes_, proba), key=lambda x: -x[1])
    return {"entities": spans, "type": ranking[0][0], "probas": {c: float(p) for c, p in ranking}}
