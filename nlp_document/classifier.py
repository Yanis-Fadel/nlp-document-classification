"""Classification du type de document à partir des entités extraites.

Quatre configurations de caractéristiques sont comparées :

- ``A`` : comptages d'entités par type ;
- ``B`` : comptages + « sac d'entités » (mots des entités préfixés par leur type,
  ordre de grandeur des montants) ;
- ``C`` : TF-IDF du texte complet ;
- ``D`` : B + texte complet.
"""
import collections
import re

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .synthetic import ENT_TYPES, doc_text

CONFIGS = {
    "A": dict(counts=True, ents=False, text=False),
    "B": dict(counts=True, ents=True, text=False),
    "C": dict(counts=False, ents=False, text=True),
    "D": dict(counts=True, ents=True, text=True),
}
CONFIG_NAMES = {
    "A": "comptages d'entités",
    "B": "comptages + sac d'entités",
    "C": "texte complet (TF-IDF)",
    "D": "entités + texte complet",
}
COUNT_NAMES = [f"nb_{t}" for t in ENT_TYPES] + ["nb_total"]


def extract_entities(tokens, tags):
    """Regroupe une séquence BIO en entités ``(type, texte)``."""
    ents, cur = [], None
    for tok, tag in zip(tokens, tags):
        if tag == "O":
            cur = None
            continue
        p, t = tag.split("-", 1)
        if p == "B" or cur is None or cur[0] != t:
            cur = [t, [tok]]
            ents.append(cur)
        else:
            cur[1].append(tok)
    return [(t, " ".join(w)) for t, w in ents]


def doc_entities(doc, tags_per_sentence=None):
    """Entités d'un document, à partir des tags annotés ou de tags prédits."""
    tags_per_sentence = tags_per_sentence or [s["tags"] for s in doc["sentences"]]
    return [e for s, tg in zip(doc["sentences"], tags_per_sentence)
            for e in extract_entities(s["tokens"], tg)]


def count_vector(ents):
    c = collections.Counter(t for t, _ in ents)
    return [c[t] for t in ENT_TYPES] + [len(ents)]


def montant_value(txt):
    """Valeur numérique d'un montant (« 1 , 5 million de dirhams » → 1 500 000)."""
    m = re.search(r"\d[\d ]*(?: ?, ?\d+)?", txt)
    if not m:
        return 0.0
    num = float(m.group().replace(" ", "").replace(",", "."))
    low = txt.lower()
    mult = 1e9 if "milliard" in low else 1e6 if "million" in low else 1e3 if "mille" in low else 1
    return num * mult


def ent_tokens(ents):
    """Transforme les entités en « mots » : ``TYPE_ORG``, ``ORG__sarl``, ``MONTANT__mag7``…"""
    toks = []
    for t, txt in ents:
        toks.append(f"TYPE_{t}")
        toks += [f"{t}__{w.lower()}" for w in txt.split() if any(ch.isalpha() for ch in w) or w in "€$"]
        if t == "MONTANT":
            v = montant_value(txt)
            toks.append(f"MONTANT__mag{len(str(int(v))) if v >= 1 else 0}")
    return " ".join(toks)


class DocFeaturizer:
    """Assemble les caractéristiques choisies en une matrice creuse."""

    def __init__(self, counts=True, ents=True, text=False):
        self.counts, self.ents, self.text = counts, ents, text

    def fit(self, ents_list, texts):
        if self.counts:
            self.scaler = StandardScaler().fit([count_vector(e) for e in ents_list])
        if self.ents:
            self.ent_vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True).fit(
                [ent_tokens(e) for e in ents_list])
        if self.text:
            self.txt_vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit(texts)
        return self

    def transform(self, ents_list, texts):
        parts = []
        if self.counts:
            parts.append(csr_matrix(self.scaler.transform([count_vector(e) for e in ents_list])))
        if self.ents:
            parts.append(self.ent_vec.transform([ent_tokens(e) for e in ents_list]))
        if self.text:
            parts.append(self.txt_vec.transform(texts))
        return hstack(parts).tocsr()

    def feature_names(self):
        names = []
        if self.counts:
            names += COUNT_NAMES
        if self.ents:
            names += list(self.ent_vec.get_feature_names_out())
        if self.text:
            names += ["txt:" + n for n in self.txt_vec.get_feature_names_out()]
        return np.array(names)


def train_classifiers(train_docs, configs=CONFIGS, C=5.0):
    """Entraîne une régression logistique par configuration, sur les entités annotées.

    Renvoie ``{clé: (featurizer, classifieur)}``.
    """
    ents = [doc_entities(d) for d in train_docs]
    texts = [doc_text(d) for d in train_docs]
    y = [d["type"] for d in train_docs]
    models = {}
    for key, cfg in configs.items():
        feat = DocFeaturizer(**cfg).fit(ents, texts)
        clf = LogisticRegression(max_iter=3000, C=C).fit(feat.transform(ents, texts), y)
        models[key] = (feat, clf)
    return models


def predict_types(model, ents_list, texts):
    feat, clf = model
    return clf.predict(feat.transform(ents_list, texts))


def save_classifiers(models, path):
    import joblib
    joblib.dump(models, path)


def load_classifiers(path):
    """Charge les classifieurs. Ne charger que des fichiers issus d'une source de confiance."""
    import joblib
    return joblib.load(path)
