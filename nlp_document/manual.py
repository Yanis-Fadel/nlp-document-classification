"""Documents réalistes rédigés et annotés à la main (40 documents).

Notation : ``[[texte|TYPE]]`` avec TYPE parmi DATE, ORG, MONTANT, PER.

- ``MANUAL_DEV`` (12 documents) : jeu de développement, utilisé pour l'analyse
  d'erreurs qui a guidé l'amélioration des gabarits ;
- ``MANUAL_TEST`` (28 documents) : test final, jamais utilisé pour concevoir le système.
"""
import re

from .synthetic import TOKEN_RE

MARK_RE = re.compile(r"\[\[(.+?)\|(DATE|ORG|MONTANT|PER)\]\]")


def parse_annotated(s):
    """Retire les balises et renvoie (texte, [(début, fin, type), ...])."""
    text, spans, pos = "", [], 0
    for m in MARK_RE.finditer(s):
        text += s[pos:m.start()]
        start = len(text)
        text += m.group(1)
        spans.append((start, len(text), m.group(2)))
        pos = m.end()
    return text + s[pos:], spans


def split_sentences(text):
    """Découpe en phrases : après . ! ? suivi d'une majuscule (sauf initiale « M. »), et aux retours à la ligne."""
    spans, start = [], 0
    for m in re.finditer(r"(?<=[.!?])(?<!\b[A-Z]\.)\s+(?=[A-ZÉÈÀÂÎÔ0-9])|\n+", text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def to_bio_sentences(text, spans):
    """Convertit un texte et ses entités (positions en caractères) en phrases BIO."""
    sents = []
    for a, b in split_sentences(text):
        toks, tags, prev = [], [], None
        for m in TOKEN_RE.finditer(text, a, b):
            ent = next((sp for sp in spans if sp[0] <= m.start() < sp[1]), None)
            tags.append("O" if ent is None else ("I-" if ent is prev else "B-") + ent[2])
            toks.append(m.group())
            prev = ent
        sents.append({"tokens": toks, "tags": tags})
    return sents


def build_manual(liste):
    docs = []
    for dtype, annotated in liste:
        text, spans = parse_annotated(annotated)
        docs.append({"type": dtype, "text": text, "spans": spans,
                     "sentences": to_bio_sentences(text, spans)})
    return docs


def load_manual():
    """Renvoie (documents de développement, documents de test final)."""
    return build_manual(MANUAL_DEV), build_manual(MANUAL_TEST)


MANUAL_DEV = [
("facture", '''FACTURE N° 2026-0457
Date : [[03/11/2026|DATE]]
Émetteur : [[Maghreb Cloud Services SARL|ORG]], Casablanca
Client : [[Société Atlantique Distribution|ORG]], à l'attention de [[Mme Hajar Mansouri|PER]]
Hébergement serveur (12 mois) : [[14 400,00 MAD|MONTANT]]
Maintenance applicative : [[3 600,00 MAD|MONTANT]]
Total HT : [[18 000,00 MAD|MONTANT]]
TVA 20 % : [[3 600,00 MAD|MONTANT]]
Total TTC : [[21 600,00 MAD|MONTANT]]
Paiement à effectuer avant le [[3 décembre 2026|DATE]].'''),
("facture", '''[[Imprimerie Al Andalous|ORG]] – Tétouan
Facture n° 1187, établie le [[22 septembre 2026|DATE]]
Destinataire : [[Lycée Ibn Khaldoun|ORG]], service économat, [[M. Tarik Benjelloun|PER]]
500 affiches A3 couleur : [[2 750 DH|MONTANT]]
2 000 flyers recto-verso : [[1 900 DH|MONTANT]]
Livraison : [[150 DH|MONTANT]]
Montant total TTC : [[4 800 DH|MONTANT]]
Règlement par chèque ou virement sous 30 jours.'''),
("facture", '''Facture INV-2026-311
Prestataire : [[Pixel Factory Studio|ORG]] (auto-entrepreneuse [[Nora Haddad|PER]])
Client : [[Café Le Cèdre|ORG]]
Date de la prestation : [[5 août 2026|DATE]]
Création du logo et de la charte graphique : [[850,00 €|MONTANT]]
Séance photo des produits : [[320,00 €|MONTANT]]
Net à payer : [[1 170,00 €|MONTANT]] (TVA non applicable)
Échéance : [[5 septembre 2026|DATE]].'''),
("contrat_licence", '''CONTRAT DE LICENCE D'EXPLOITATION
Entre [[DataSoft Maroc SA|ORG]], représentée par [[M. Driss Kabbaj|PER]], ci-après le Concédant, et [[Banque Populaire du Nord|ORG]], ci-après le Licencié.
Le Concédant accorde au Licencié une licence non exclusive du logiciel ScoreRisk à compter du [[1 janvier 2027|DATE]] pour une durée de trois ans.
La redevance annuelle est fixée à [[250 000 dirhams|MONTANT]], payable au plus tard le [[31 janvier|DATE]] de chaque année.
Toute cession de la licence à un tiers est interdite.'''),
("contrat_licence", '''ACCORD DE LICENCE DE MARQUE
Le présent accord, signé à Rabat le [[15 juin 2026|DATE]], lie la société [[Argana Cosmetics|ORG]], propriétaire de la marque « Argana », à la société [[Bio Nature Distribution SARL|ORG]], représentée par sa gérante [[Mme Latifa Ziani|PER]].
Le licencié est autorisé à apposer la marque sur ses produits pour le territoire marocain jusqu'au [[30 juin 2029|DATE]].
En contrepartie, il versera une somme forfaitaire de [[80 000 MAD|MONTANT]] à la signature, puis 5 % du chiffre d'affaires réalisé.'''),
("contrat_licence", '''Contrat de licence logicielle (SaaS)
Entre : [[CloudRH Technologies|ORG]], ci-après l'Éditeur, et [[Hôpital Privé Les Oliviers|ORG]], représenté par son directeur, [[Dr Kamal Essaidi|PER]].
L'Éditeur concède un droit d'accès à sa plateforme de gestion du personnel pour 250 utilisateurs.
Prix de l'abonnement : [[36 000 €|MONTANT]] HT par an.
Durée : du [[1er mars 2026|DATE]] au [[28 février 2027|DATE]].
Le contrat a été signé le [[20 février 2026|DATE]].'''),
("rapport_etude", '''Rapport d'étude : le marché des énergies renouvelables au Maroc
Étude réalisée par le cabinet [[Green Insight Consulting|ORG]].
Commanditaire : [[Agence Marocaine pour l'Efficacité Énergétique|ORG]].
L'enquête a été conduite entre [[mars 2026|DATE]] et [[juin 2026|DATE]] auprès de 120 entreprises.
Le marché est estimé à [[4 200 000 000 MAD|MONTANT]] en [[2025|DATE]]. Nous recommandons un investissement initial de [[15 000 000 MAD|MONTANT]].
Chef de mission : [[Salim Berrechid|PER]].'''),
("rapport_etude", '''Étude de faisabilité – Plateforme logistique de Kénitra
Rapport final remis le [[10 octobre 2026|DATE]] au conseil d'administration de [[Port Logistique Atlantique|ORG]].
L'étude, conduite par [[Meridian Strategy Partners|ORG]] sous la direction de [[Hicham Ouali|PER]], porte sur la construction d'un entrepôt de 40 000 m².
Le coût total du projet est évalué à [[320 millions de dirhams|MONTANT]], pour un retour sur investissement attendu en [[2033|DATE]].
Les entretiens menés avec [[Office National des Chemins de Fer|ORG]] confirment l'intérêt d'une connexion ferroviaire.'''),
("rapport_etude", '''Note de synthèse – Usage du numérique dans les PME
Financeur : [[Chambre de Commerce, d'Industrie et de Services de Fès-Meknès|ORG]].
Période d'enquête : du [[2 mai 2026|DATE]] au [[15 juillet 2026|DATE]], 300 PME interrogées.
Le budget moyen consacré au numérique est de [[45 000 DH|MONTANT]] par an et par entreprise.
Selon [[Mme Rim Alaoui|PER]], responsable de l'étude, la formation des salariés reste le principal frein.'''),
("article_scientifique", '''Détection automatique de discours haineux en darija
[[Amina Rahmouni|PER]], [[Yassine Belhaj|PER]], [[Université Mohammed V de Rabat|ORG]]
Résumé : nous proposons un modèle de type transformeur adapté au dialecte marocain écrit en caractères latins.
Les expériences menées sur deux corpus montrent un gain de 6 points de F1 par rapport aux approches existantes.
Ces travaux ont été financés par le [[Centre National pour la Recherche Scientifique et Technique|ORG]].
Article soumis le [[12 février 2026|DATE]].'''),
("article_scientifique", '''Prévision de la production photovoltaïque par réseaux de neurones récurrents
[[S. Bouzid|PER]], [[Pr Ahmed Lamrini|PER]]
[[École Nationale Supérieure d'Arts et Métiers de Meknès|ORG]]
Résumé : nous comparons des modèles LSTM et GRU pour prévoir la production d'une centrale solaire à l'horizon de 24 heures.
Les données couvrent la période de [[janvier 2022|DATE]] à [[décembre 2024|DATE]].
Financement : [[150 000 MAD|MONTANT]], [[Institut de Recherche en Énergie Solaire et Énergies Nouvelles|ORG]].'''),
("article_scientifique", '''Évaluation des grands modèles de langage pour la correction automatique de copies
[[Dr Hélène Marchand|PER]] et [[Victor Lemaire|PER]], [[Laboratoire Lorrain de Recherche en Informatique|ORG]], Nancy
Manuscrit reçu le [[3 avril 2026|DATE]], version révisée le [[18 juin 2026|DATE]].
Nous remercions [[Baptiste Royer|PER]] pour la mise à disposition du corpus annoté.
Mots-clés : évaluation, apprentissage automatique, éducation.'''),
]

MANUAL_TEST = [
# ---------------------------------------------------------------- factures
("facture", '''[[Fiduciaire El Wafa|ORG]]
Note d'honoraires n° 2026/112 du [[30 septembre 2026|DATE]]
Client : [[Boulangerie Les Délices du Souss|ORG]]
Tenue de la comptabilité du troisième trimestre : [[4 500,00 DH|MONTANT]]
Déclaration de TVA : [[600,00 DH|MONTANT]]
Total à régler : [[5 100,00 DH|MONTANT]] avant le [[15 octobre 2026|DATE]].'''),
("facture", '''Facture
[[Électricité Générale Benkirane|ORG]], 12 rue Ibn Sina, Meknès
Facturé à : [[M. Anas Chakir|PER]]
Date : [[02.06.2026|DATE]]
Remplacement du tableau électrique, fournitures comprises : [[3 200 MAD|MONTANT]]
Main-d'œuvre (6 heures) : [[900 MAD|MONTANT]]
Net à payer : [[4 100 MAD|MONTANT]]
Merci de votre confiance.'''),
("facture", '''[[Hôtel Riad Zitoun|ORG]] – Marrakech
Facture n° 7781 du [[19 avril 2026|DATE]]
Client : [[Association des Jeunes Ingénieurs|ORG]], représentée par [[Mme Sanaa Ftouh|PER]]
Hébergement, 4 chambres pendant 2 nuits : [[6 400,00 MAD|MONTANT]]
Restauration : [[2 150,00 MAD|MONTANT]]
Taxe de séjour : [[240,00 MAD|MONTANT]]
Total TTC : [[8 790,00 MAD|MONTANT]]'''),
("facture", '''FACTURE FR-2026-0093
Émise par [[Logiciels Hexagone SAS|ORG]], Lyon, le [[1er juillet 2026|DATE]]
À l'attention de [[Julie Perrin|PER]], service achats de [[Transports Morel|ORG]]
Abonnement annuel PlanRoute (25 licences) : [[2 875,00 €|MONTANT]]
Formation des utilisateurs : [[600,00 €|MONTANT]]
Total HT : [[3 475,00 €|MONTANT]]
TVA 20 % : [[695,00 €|MONTANT]]
Total TTC : [[4 170,00 €|MONTANT]]
Règlement à 30 jours, soit au plus tard le [[31 juillet 2026|DATE]].'''),
("facture", '''[[Garage Atlas Auto|ORG]]
Facture du [[12/01/2026|DATE]], cliente : [[Karima Lahbabi|PER]]
Vidange et filtres : [[650 DH|MONTANT]]
Plaquettes de frein avant : [[480 DH|MONTANT]]
Total : [[1 130 DH|MONTANT]], payé en espèces.'''),
("facture", '''Facture n° 2026-041 du [[28 mars 2026|DATE]]
Prestataire : [[Insight Data Consulting|ORG]]
Client : [[Université Hassan II de Casablanca|ORG]], à l'attention du [[Pr Mounir Saadi|PER]]
Animation de deux ateliers de formation en science des données : [[18 000,00 MAD|MONTANT]]
Frais de déplacement : [[1 250,00 MAD|MONTANT]]
Total TTC : [[19 250,00 MAD|MONTANT]]'''),
("facture", '''Facture n° 58
[[Sophie Garnier|PER]], traductrice indépendante
Client : [[Éditions du Littoral|ORG]]
Traduction d'un manuscrit de 320 pages, livrée le [[10 novembre 2026|DATE]]
Montant : [[2 400 €|MONTANT]], soit [[deux mille quatre cents euros|MONTANT]]
Paiement attendu sous quinzaine.'''),
# ---------------------------------------------------------------- contrats de licence
("contrat_licence", '''CONTRAT DE LICENCE DE BREVET
Entre [[Laboratoires Pharmaceutiques du Maghreb|ORG]], le Concédant, et [[Medisud SA|ORG]], le Licencié, représentée par son président, [[M. Rachid Amrani|PER]].
Le Concédant accorde une licence exclusive d'exploitation du brevet n° MA 45812 pour le territoire africain.
Le Licencié versera un droit d'entrée de [[1,5 million de dirhams|MONTANT]], puis des redevances de 4 % sur les ventes nettes.
Le contrat entre en vigueur le [[1er septembre 2026|DATE]] pour une durée de dix ans.'''),
("contrat_licence", '''Licence d'utilisation de base de données
La société [[GeoMaps Afrique|ORG]] autorise [[Commune de Salé|ORG]] à utiliser sa base de données cartographique pour ses services internes.
La licence est consentie pour une durée de deux ans à compter du [[15 janvier 2026|DATE]].
Prix : [[120 000 DH|MONTANT]] par an, payable d'avance.
Fait en deux exemplaires, le [[8 janvier 2026|DATE]]. Signataires : [[Omar Senhaji|PER]] et [[Leïla Bouhlal|PER]].'''),
("contrat_licence", '''Contrat de licence de droits musicaux
Le compositeur [[Mehdi Rami|PER]], le Concédant, autorise [[Studio Lumière Productions|ORG]] à utiliser l'œuvre « Nuit d'été » dans le film documentaire « Racines ».
En contrepartie, le producteur versera une rémunération forfaitaire de [[15 000 €|MONTANT]].
La licence est valable dans le monde entier jusqu'au [[31 décembre 2031|DATE]].
Signé à Paris, le [[4 mars 2026|DATE]].'''),
("contrat_licence", '''Contrat de franchise et de licence de marque
Entre [[Café Noir Franchise SARL|ORG]], ci-après le Franchiseur, et [[M. Youssef Hilali|PER]], ci-après le Franchisé.
Le Franchiseur concède au Franchisé le droit d'utiliser la marque « Café Noir » pour un point de vente situé à Agadir.
Droit d'entrée : [[200 000 MAD|MONTANT]]. Redevance mensuelle : 5 % du chiffre d'affaires.
Durée : cinq ans à compter du [[1er avril 2026|DATE]].'''),
("contrat_licence", '''CONTRAT DE LICENCE SAAS N° 2026-17
L'éditeur [[Optimum Paie SAS|ORG]] met à disposition de [[Groupe Vaillant Distribution|ORG]] sa solution de gestion de la paie.
Le client est représenté par [[Mme Christine Aubert|PER]], directrice des ressources humaines.
Redevance : [[4 800 €|MONTANT]] HT par trimestre.
Date d'effet : [[1er février 2026|DATE]]. Le contrat pourra être résilié avec un préavis de trois mois.'''),
("contrat_licence", '''Accord de licence technologique
Le présent accord est conclu le [[22 mai 2026|DATE]] entre [[Université Cadi Ayyad|ORG]], titulaire du procédé de dessalement solaire, et [[AquaTech Maroc|ORG]].
L'université est représentée par son président, le [[Pr Abdelaziz Kettani|PER]].
[[AquaTech Maroc|ORG]] versera une somme de [[500 000 dirhams|MONTANT]] à la signature et 3 % des ventes réalisées grâce au procédé.
L'accord expire le [[21 mai 2036|DATE]].'''),
("contrat_licence", '''Contrat de concession de licence de logiciel embarqué
Concédant : [[Embedded Vision Labs|ORG]], Grenoble. Licencié : [[Moto Rif Industrie|ORG]], Tanger.
Le Licencié peut intégrer le logiciel dans ses calculateurs pendant cinq ans.
Redevance : [[12 €|MONTANT]] par unité produite, avec un minimum annuel garanti de [[60 000 €|MONTANT]].
Signature le [[17 octobre 2026|DATE]], par [[Paul Mercadier|PER]] et [[Nabil Ghazi|PER]].'''),
# ---------------------------------------------------------------- rapports d'étude
("rapport_etude", '''Rapport annuel d'activité
[[Fondation Marocaine pour la Jeunesse|ORG]]
En [[2025|DATE]], la fondation a accompagné 3 400 jeunes dans 12 régions.
Le budget de fonctionnement s'est élevé à [[27,4 millions de dirhams|MONTANT]], financé à 60 % par des dons privés.
Le rapport a été validé par le conseil d'administration le [[14 mars 2026|DATE]], sous la présidence de [[Mme Najat Bennis|PER]].'''),
("rapport_etude", '''Étude d'impact environnemental – Parc éolien de Tarfaya
Maître d'ouvrage : [[Énergies du Sud SA|ORG]]. Bureau d'études : [[Environnement Conseil Ingénierie|ORG]].
Les relevés de terrain ont été effectués entre [[avril 2025|DATE]] et [[mars 2026|DATE]].
Le coût des mesures compensatoires est estimé à [[8,5 millions de dirhams|MONTANT]].
L'étude conclut que l'impact sur les oiseaux migrateurs reste modéré, sous réserve d'un suivi annuel.'''),
("rapport_etude", '''Enquête de satisfaction des usagers des transports publics
Réalisée par [[Institut Opinions & Marchés|ORG]] pour [[Régie Autonome des Transports de Rabat|ORG]].
1 200 usagers ont été interrogés du [[6 septembre 2026|DATE]] au [[20 septembre 2026|DATE]].
62 % des personnes interrogées se déclarent satisfaites de la ponctualité.
Responsable de l'enquête : [[Driss Mouline|PER]].'''),
("rapport_etude", '''Rapport d'audit organisationnel
Mission confiée au cabinet [[Audit & Performance Partners|ORG]] par la direction générale de [[Société Nationale des Eaux du Nord|ORG]].
La mission s'est déroulée de [[janvier 2026|DATE]] à [[avril 2026|DATE]] sous la responsabilité de [[Fabien Leroux|PER]].
Les économies potentielles identifiées atteignent [[2,3 millions d'euros|MONTANT]] par an.
Ce rapport a été remis le [[30 avril 2026|DATE]].'''),
("rapport_etude", '''Étude sectorielle : le tourisme rural dans la région de Chefchaouen
Commanditée par [[Conseil Régional de Tanger-Tétouan-Al Hoceïma|ORG]], cette étude dresse un état des lieux de l'offre d'hébergement rural.
La région compte 214 gîtes, pour un chiffre d'affaires estimé à [[96 millions de dirhams|MONTANT]] en [[2025|DATE]].
Les auteurs, [[Hajar Benmoussa|PER]] et [[Amine Tazi|PER]], recommandent la création d'un label de qualité.
Date de publication : [[novembre 2026|DATE]].'''),
("rapport_etude", '''Étude de marché – Vente de cosmétiques bio en ligne
Préparée par [[Studio Marketing Nova|ORG]] pour [[Belle Argane|ORG]], le [[12 février 2026|DATE]].
Le panier moyen observé est de [[38 €|MONTANT]], pour 2,4 commandes par client et par an.
Nous estimons le marché adressable à [[45 millions d'euros|MONTANT]].
Contact : [[Inès Moreau|PER]].'''),
("rapport_etude", '''Rapport d'évaluation du programme « Écoles numériques »
Évaluateur : [[Centre d'Études et de Recherches en Éducation|ORG]].
Financement du programme : [[Banque Africaine de Développement|ORG]], pour un montant total de [[40 millions de dollars|MONTANT]].
L'évaluation, conduite de [[2024|DATE]] à [[2026|DATE]] dans 150 écoles, montre une amélioration des résultats en mathématiques.
Coordinatrice : [[Dr Siham El Fassi|PER]].'''),
# ---------------------------------------------------------------- articles scientifiques
("article_scientifique", '''Segmentation d'images médicales par apprentissage semi-supervisé
[[Karim Ouhssain|PER]], [[Lina Haddioui|PER]] et [[Pr Michel Durand|PER]]
[[Laboratoire de Recherche en Informatique et Télécommunications|ORG]], [[Université Abdelmalek Essaâdi|ORG]]
Résumé : nous proposons une méthode qui réduit de moitié le besoin en images annotées.
Reçu le [[5 janvier 2026|DATE]] ; accepté le [[2 mai 2026|DATE]].'''),
("article_scientifique", '''Impact du changement climatique sur les rendements céréaliers au Maroc
[[Y. Bakkali|PER]], [[F. Zahraoui|PER]]
[[Institut National de la Recherche Agronomique|ORG]], Rabat
Nous analysons trois décennies de données issues de 45 stations météorologiques.
Ces travaux ont reçu le soutien de [[Fonds International de Développement Agricole|ORG]], avec une subvention de [[85 000 dollars|MONTANT]].
Publié en ligne le [[23 août 2026|DATE]].'''),
("article_scientifique", '''Une approche par graphes pour la détection de fraude bancaire
[[Émilie Caron|PER]] ([[Université Paris-Saclay|ORG]]), [[Rayan Benali|PER]] ([[Banque Commerciale du Sahel|ORG]])
Résumé : nous modélisons les transactions comme un graphe dynamique et appliquons des réseaux de neurones sur graphes.
Sur un jeu de 2 millions de transactions, le rappel atteint 91 %.
Présenté à la conférence EGC en [[janvier 2027|DATE]].'''),
("article_scientifique", '''Étude de la dégradation des panneaux photovoltaïques en milieu désertique
[[Dr Ahmed Ait Lahcen|PER]], [[Sara Mellouki|PER]]
[[Centre de Recherche sur les Énergies Renouvelables|ORG]] et [[École Mohammadia d'Ingénieurs|ORG]]
Les mesures, réalisées de [[2021|DATE]] à [[2025|DATE]], montrent une perte de rendement de 0,8 % par an.
Ce projet a été financé à hauteur de [[2,1 millions de dirhams|MONTANT]].
Mots-clés : photovoltaïque, vieillissement, climat aride.'''),
("article_scientifique", '''Analyse automatique du sentiment dans les avis clients en darija et en français
[[Hamza Rhazi|PER]] et [[Meryem Alaoui|PER]], [[Université Ibn Tofail|ORG]], Kénitra
Nous constituons un corpus de 25 000 avis annotés et comparons trois modèles de langue.
Nous remercions [[Société Marocaine des Télécoms|ORG]] pour l'accès aux données anonymisées.
Article reçu le [[9 juillet 2026|DATE]].'''),
("article_scientifique", '''Vers une évaluation équitable des systèmes de recommandation
[[Antoine Lefort|PER]], [[Claire Dumas|PER]]
[[Inria|ORG]] et [[Université de Lille|ORG]]
Résumé : nous montrons que les métriques usuelles favorisent les articles populaires et proposons une correction.
Financement : [[Agence Nationale de la Recherche|ORG]], projet FAIR-REC, [[350 000 €|MONTANT]].
Soumis le [[14 octobre 2026|DATE]].'''),
("article_scientifique", '''Optimisation des tournées de collecte des déchets par algorithmes génétiques
[[Pr Nadia Elkhatib|PER]], [[Othmane Berrada|PER]]
[[Faculté des Sciences et Techniques de Settat|ORG]]
Notre méthode réduit de 17 % la distance parcourue par les camions de collecte.
Les auteurs remercient [[Commune de Settat|ORG]] pour la mise à disposition des données.
Version finale : [[3 juin 2026|DATE]].'''),
]
