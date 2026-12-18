"""Génération du corpus synthétique annoté au format BIO.

Chaque document est construit à partir de gabarits de phrases propres à son type
(contrat de licence, facture, rapport d'étude, article scientifique). Les entités
DATE, ORG, MONTANT et PER sont insérées par des générateurs aléatoires, ce qui
donne une annotation BIO exacte. Les réservoirs de noms sont séparés entre
entraînement et test pour mesurer la généralisation à des noms inédits.
"""
import random, re
import numpy as np

ENT_TYPES = ["DATE", "ORG", "MONTANT", "PER"]
LABELS = ["O"] + [f"{p}-{t}" for t in ENT_TYPES for p in ("B", "I")]
DOC_TYPES = ["contrat_licence", "rapport_etude", "facture", "article_scientifique"]

# ---------- Réservoirs d'entités (séparés train / test pour mesurer la généralisation) ----------
ORG_ROOTS = ["Atlas", "Nova", "Sigma", "Orion", "Helios", "Vega", "Delta", "Arcadia", "Zenith", "Horizon",
             "Altis", "Kepler", "Lumen", "Optima", "Quantis", "Sirius", "Titan", "Vertex", "Aurora", "Boréal",
             "Cobalt", "Electra", "Fidelis", "Galaxia", "Ibis", "Jade", "Lyra", "Meridian", "Nexus", "Oasis",
             "Polaris", "Rubis", "Saphir", "Tamaris", "Ultra", "Volta", "Wind", "Xenon", "Yasmine", "Zéphyr",
             "Agora", "Brio", "Cèdre", "Dune", "Ecrin", "Falcon", "Granit", "Hermès", "Iris", "Kairos"]
VILLES = ["Casablanca", "Rabat", "Marrakech", "Fès", "Tanger", "Agadir", "Paris", "Lyon", "Toulouse",
          "Bordeaux", "Lille", "Grenoble", "Montréal", "Genève", "Bruxelles", "Nantes", "Oujda", "Meknès"]
PRENOMS = ["Youssef", "Salma", "Karim", "Imane", "Mehdi", "Sara", "Omar", "Leila", "Hamza", "Nadia",
           "Pierre", "Marie", "Julien", "Camille", "Thomas", "Claire", "Antoine", "Sophie", "Lucas", "Emma",
           "Ayoub", "Khadija", "Rachid", "Fatima", "Nicolas", "Laura", "Adil", "Zineb", "Hugo", "Inès"]
NOMS = ["Benali", "El Amrani", "Alaoui", "Bennani", "Tazi", "Idrissi", "Chraibi", "Berrada", "Fassi", "Lahlou",
        "Martin", "Bernard", "Dubois", "Durand", "Lefebvre", "Moreau", "Laurent", "Simon", "Michel", "Garcia",
        "Ouazzani", "Kettani", "Sefrioui", "Naciri", "Roux", "Fournier", "Girard", "Bonnet", "Mercier", "Blanc"]
PROD_SUFFIX = ["Flow", "Suite", "Pilot", "Data", "Soft", "Pro", "One", "Track", "Desk", "Cloud", "Risk", "Map"]
MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]


def split_pool(lst, seed=0, ratio=0.75):
    l = lst[:]
    random.Random(seed).shuffle(l)
    k = int(len(l) * ratio)
    return l[:k], l[k:]


POOLS = {}
for name, lst in [("roots", ORG_ROOTS), ("villes", VILLES), ("prenoms", PRENOMS), ("noms", NOMS)]:
    POOLS[name] = dict(zip(("train", "test"), split_pool(lst)))


# Style des entités selon le type de document (comme dans la réalité : un article cite des
# universités, une facture des SARL, un rapport des montants très élevés...).
# Avec une probabilité de 25 %, on tire un style au hasard pour garder du bruit.
ORG_STYLE = {
    "contrat_licence": ["{r} SA", "{r} Technologies", "{r} Software", "{r} Digital", "{r} Systems"],
    "facture": ["{r} SARL", "{r} Services", "{r} Logistique", "{r} Solutions", "{r} Industries"],
    "rapport_etude": ["{r} Consulting", "{r} Group", "Agence de Développement de {v}",
                      "Observatoire Régional de {v}", "Chambre de Commerce de {v}", "{r} Énergie"],
    "article_scientifique": ["Université de {v}", "Laboratoire d'Informatique de {v}",
                             "Institut National de Recherche de {v}", "École Supérieure de Technologie de {v}",
                             "Centre de Recherche de {v}", "{r} Pharma"],
}
PER_STYLE = {
    "contrat_licence": ["M. {n}", "Mme {n}", "{p} {n}"],
    "facture": ["M. {n}", "Mme {n}"],
    "rapport_etude": ["{p} {n}", "{p} {n}", "M. {n}"],
    "article_scientifique": ["Dr {p} {n}", "{i}. {n}", "{p} {n}", "Pr {n}"],
}
MONTANT_RANGE = {  # (min, max, probabilité d'avoir des centimes)
    "contrat_licence": (5_000, 500_000, 0.2),
    "facture": (50, 20_000, 0.7),
    "rapport_etude": (100_000, 50_000_000, 0.05),
    "article_scientifique": (10_000, 2_000_000, 0.1),
}


class EntityFactory:
    def __init__(self, split, rng):
        self.p = {k: v[split] for k, v in POOLS.items()}
        self.r = rng
        self.dtype = "facture"

    def _style(self):
        return self.dtype if self.r.random() < 0.75 else self.r.choice(DOC_TYPES)

    def ORG(self):
        r = self.r
        return r.choice(ORG_STYLE[self._style()]).format(r=r.choice(self.p["roots"]), v=r.choice(self.p["villes"]))

    def PER(self):
        r = self.r
        p, n = r.choice(self.p["prenoms"]), r.choice(self.p["noms"])
        return r.choice(PER_STYLE[self._style()]).format(p=p, n=n, i=p[0])

    def DATE(self):
        r = self.r
        d, m, y = r.randint(1, 28), r.randint(1, 12), r.randint(2015, 2030)
        if r.random() < 0.05:
            return str(y)                                   # année seule (« en 2025 »)
        return r.choice([f"{d} {MOIS[m-1]} {y}", f"{d:02d}/{m:02d}/{y}", f"{MOIS[m-1]} {y}",
                         f"{y}-{m:02d}-{d:02d}", f"{d}.{m:02d}.{y}", f"1er {MOIS[m-1]} {y}",
                         f"{d} {MOIS[m-1]} {y}"])

    def DATEJM(self):                                       # jour + mois, sans année
        r = self.r
        return r.choice([f"{r.randint(2, 28)} {r.choice(MOIS)}", f"1er {r.choice(MOIS)}"])

    def PRODUIT(self):                                      # nom de logiciel / marque (étiqueté O)
        r = self.r
        return r.choice([f"{r.choice(self.p['roots'])}{r.choice(PROD_SUFFIX)}",
                         f"{r.choice(self.p['roots'])} {r.choice(PROD_SUFFIX)}",
                         r.choice(self.p['roots'])])

    def MONTANT(self):
        r = self.r
        lo, hi, pc = MONTANT_RANGE[self._style()]
        v = int(round(10 ** r.uniform(np.log10(lo), np.log10(hi))))  # tirage log-uniforme
        s = f"{v:,}".replace(",", " ")
        cents = f",{r.randint(0, 99):02d}" if r.random() < pc else ""
        if v >= 1_000_000 and r.random() < 0.5:             # montant en toutes lettres
            cur = r.choice(["de dirhams", "d'euros", "de dollars", "de DH"])
            if v >= 1_000_000_000:
                num, unit = f"{v / 1e9:.1f}".replace(".", ","), "milliards"
            else:
                num = r.choice([f"{v / 1e6:.0f}", f"{v / 1e6:.1f}".replace(".", ",")])
                unit = "million" if float(num.replace(",", ".")) < 2 else "millions"
            return f"{num} {unit} {cur}"
        return r.choice([f"{s}{cents} €", f"{s}{cents} euros", f"{s}{cents} MAD", f"{s} dirhams",
                         f"{s}{cents} EUR", f"{s} DH", f"{s} dollars", f"{s}{cents} USD"])


# ---------- Gabarits de phrases par type de document ----------
T = {
"contrat_licence": [
 "Le présent contrat de licence est conclu le {DATE} entre {ORG} et {ORG} .",
 "{ORG} , représentée par {PER} , ci-après dénommée le Concédant .",
 "Le Licencié , {ORG} , représenté par {PER} , accepte les conditions suivantes .",
 "Le Concédant accorde une licence non exclusive d'utilisation du logiciel .",
 "En contrepartie , le Licencié versera une redevance annuelle de {MONTANT} .",
 "Une redevance initiale de {MONTANT} sera payée au plus tard le {DATE} .",
 "La licence prend effet le {DATE} et expire le {DATE} .",
 "Le contrat est renouvelable par tacite reconduction pour une durée d'un an .",
 "Toute sous-licence est interdite sans l'accord écrit de {ORG} .",
 "En cas de résiliation anticipée , une pénalité de {MONTANT} sera due .",
 "Le présent accord est régi par le droit applicable et signé par {PER} .",
 "Les droits de propriété intellectuelle restent la propriété exclusive du Concédant .",
 "Le Concédant accorde au Licencié une licence d'utilisation du logiciel {PRODUIT} .",
 "La marque « {PRODUIT} » reste la propriété exclusive de {ORG} .",
 "La redevance est payable au plus tard le {DATEJM} de chaque année .",
 "Concédant : {ORG} , {VILLE} . Licencié : {ORG} , {VILLE} .",
],
"rapport_etude": [
 "Rapport d'étude réalisé par {ORG} pour le compte de {ORG} .",
 "Cette étude de marché a été menée entre {DATE} et {DATE} .",
 "L'objectif de l'étude est d'évaluer la faisabilité du projet dans la région .",
 "Le budget total alloué à l'étude s'élève à {MONTANT} .",
 "L'équipe projet était dirigée par {PER} , chef de mission chez {ORG} .",
 "Les résultats montrent une croissance de la demande sur les trois dernières années .",
 "Le chiffre d'affaires du secteur est estimé à {MONTANT} en {DATE} .",
 "Des entretiens ont été conduits avec les responsables de {ORG} .",
 "Nous recommandons un investissement initial de {MONTANT} .",
 "Le rapport final a été remis le {DATE} au comité de pilotage .",
 "La synthèse des recommandations figure en annexe du présent rapport .",
 "Selon {PER} , les risques identifiés restent maîtrisables .",
 "Les données ont été analysées avec l'outil {PRODUIT} .",
 "Le marché est estimé à {MONTANT} à l'horizon {DATE} .",
 "Commanditaire : {ORG} , {VILLE} .",
],
"facture": [
 "Facture n° {NUM} émise le {DATE} par {ORG} .",
 "Client : {ORG} , à l'attention de {PER} .",
 "Prestation de services informatiques : {MONTANT} .",
 "Licence logicielle annuelle : {MONTANT} .",
 "Frais de déplacement : {MONTANT} .",
 "Total HT : {MONTANT} .",
 "TVA 20 % : {MONTANT} .",
 "Total TTC à payer : {MONTANT} .",
 "Date d'échéance du paiement : {DATE} .",
 "Paiement par virement bancaire à l'ordre de {ORG} .",
 "Tout retard de paiement entraînera des pénalités de {MONTANT} .",
 "Merci de rappeler la référence de la facture lors du règlement .",
 "Abonnement annuel au logiciel {PRODUIT} : {MONTANT} .",
 "Émetteur : {ORG} – {VILLE} .",
 "Paiement à réception , au plus tard le {DATEJM} .",
],
"article_scientifique": [
 "{PER} , {PER} et {PER} , {ORG} .",
 "Résumé : nous proposons une nouvelle méthode d'apprentissage profond .",
 "Ces travaux ont été financés par {ORG} .",
 "Les expériences ont été menées au sein de {ORG} .",
 "Nos résultats surpassent l'état de l'art sur trois jeux de données publics .",
 "Les travaux antérieurs de {PER} ont montré les limites des approches classiques .",
 "Article soumis le {DATE} et accepté le {DATE} .",
 "Nous remercions {PER} de {ORG} pour ses précieux commentaires .",
 "La méthode proposée réduit l'erreur de classification de manière significative .",
 "Le code source sera rendu public après publication .",
 "Ce projet a bénéficié d'une subvention de {MONTANT} .",
 "Mots-clés : apprentissage automatique , traitement du langage , évaluation .",
 "Le code source est disponible dans la bibliothèque {PRODUIT} .",
 "{PER} ( {ORG} ) , {PER} ( {ORG} ) .",
 "{ORG} , {VILLE} .",
],
}
# Phrases génériques partagées par tous les types (rendent la classification moins triviale)
GENERIC = [
 "Fait à {VILLE} , le {DATE} .",
 "Contact : {PER} , {ORG} .",
 "Document confidentiel , diffusion restreinte .",
 "Pour toute question , veuillez contacter {PER} .",
 "Version du document mise à jour le {DATE} .",
 "{ORG} – {VILLE} .",
]

# Titres de documents (étiquetés O) : apprennent au modèle qu'un en-tête en majuscules
# comme « CONTRAT DE LICENCE » n'est pas une organisation.
TITLES = {
 "contrat_licence": ["Contrat de licence", "Contrat de licence de logiciel", "Accord de licence",
                     "Accord de licence d'utilisation", "Contrat de licence d'exploitation",
                     "Contrat de concession de licence", "Contrat de licence de marque",
                     "Contrat de licence de brevet", "Licence d'utilisation de logiciel"],
 "facture": ["Facture", "Facture n° {NUM}", "Note d'honoraires", "Facture proforma",
             "Facture de prestation", "Facture de vente", "Facture n° {NUM} du {DATE}"],
 "rapport_etude": ["Rapport d'étude", "Étude de marché", "Étude de faisabilité", "Rapport final",
                   "Note de synthèse", "Rapport d'évaluation", "Étude sectorielle", "Rapport d'audit",
                   "Étude d'impact"],
 "article_scientifique": ["Apprentissage profond pour la {SUJET}", "Une nouvelle approche pour la {SUJET}",
                          "Étude comparative des méthodes de {SUJET}", "Modèles neuronaux pour la {SUJET}",
                          "Vers une meilleure {SUJET}", "Évaluation des approches de {SUJET}"],
}
SUJETS = ["détection d'anomalies", "classification de textes", "prévision de la demande",
          "reconnaissance de la parole", "segmentation d'images", "traduction automatique",
          "recommandation de contenus", "analyse de sentiments", "gestion de l'énergie"]
SUFFIXES_TITRE = ["– plateforme logistique", "– logiciel de gestion", "– énergies renouvelables",
                  "– secteur bancaire", "– transport urbain", "– services numériques"]

TOKEN_RE = re.compile(r"\w+(?:['’\-]\w+)*|[^\w\s]")


def tokenize(s):
    return TOKEN_RE.findall(s)


def fill(template, ef):
    # Remplit un gabarit et renvoie (tokens, tags BIO)
    tokens, tags = [], []
    for part in re.split(r"(\{[A-Z]+\})", template):
        if not part:
            continue
        m = re.fullmatch(r"\{([A-Z]+)\}", part)
        if m and m.group(1) in ENT_TYPES + ["DATEJM"]:
            ent = "DATE" if m.group(1) == "DATEJM" else m.group(1)
            toks = tokenize(getattr(ef, m.group(1))())
            tokens += toks
            tags += [f"B-{ent}"] + [f"I-{ent}"] * (len(toks) - 1)
        elif m and m.group(1) == "VILLE":
            toks = tokenize(ef.r.choice(ef.p["villes"]))
            tokens += toks; tags += ["O"] * len(toks)
        elif m and m.group(1) in ("PRODUIT", "SUJET"):
            val = ef.PRODUIT() if m.group(1) == "PRODUIT" else ef.r.choice(SUJETS)
            toks = tokenize(val)
            tokens += toks; tags += ["O"] * len(toks)
        elif m and m.group(1) == "NUM":
            toks = [f"{ef.r.choice(['F', 'FA', 'INV'])}-{ef.r.randint(1000, 99999)}"]
            tokens += toks; tags += ["O"]
        else:
            toks = tokenize(part)
            tokens += toks; tags += ["O"] * len(toks)
    return tokens, tags


def make_documents(n_per_type, split, seed):
    rng = random.Random(seed)
    ef = EntityFactory(split, rng)
    docs = []
    for dtype in DOC_TYPES:
        ef.dtype = dtype
        for _ in range(n_per_type):
            k = rng.randint(4, 8)
            temps = rng.sample(T[dtype], k) + rng.sample(GENERIC, rng.randint(0, 2))
            rng.shuffle(temps)
            sents = [fill(t, ef) for t in temps]
            if rng.random() < 0.7:                         # titre en tête de document
                title = rng.choice(TITLES[dtype])
                if dtype != "article_scientifique" and rng.random() < 0.3:
                    title += " " + rng.choice(SUFFIXES_TITRE)
                toks, tgs = fill(title, ef)
                if rng.random() < 0.5:                     # en-tête en majuscules
                    toks = [t.upper() for t in toks]
                sents.insert(0, (toks, tgs))
            docs.append({"type": dtype,
                         "sentences": [{"tokens": a, "tags": b} for a, b in sents]})
    rng.shuffle(docs)
    return docs


def sentences_of(docs):
    """Liste à plat de toutes les phrases (tokens + tags) d'une liste de documents."""
    return [s for d in docs for s in d["sentences"]]


def doc_text(doc):
    """Texte d'un document reconstitué à partir de ses tokens."""
    return " ".join(" ".join(s["tokens"]) for s in doc["sentences"])


def build_synthetic_splits(n_train=250, n_val=40, n_test=75):
    """Jeux train / validation / test (nombre de documents par type).

    Train et validation utilisent le réservoir de noms « train » ; le test
    n'utilise que des noms jamais vus.
    """
    return {
        "train": make_documents(n_train, "train", seed=1),
        "val": make_documents(n_val, "train", seed=2),
        "test": make_documents(n_test, "test", seed=3),
    }
