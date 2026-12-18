# Extraction d'entités et classification de documents en français

Système de traitement automatique de documents (contrats de licence, factures, rapports d'études, articles scientifiques) qui **extrait les entités clés** (dates, organisations, montants, personnes) avec un modèle **CamemBERT fine-tuné**, puis **prédit le type de document** et produit un rapport HTML.

**Technologies :** Python · PyTorch · Hugging Face Transformers et Datasets · CamemBERT · scikit-learn · seqeval · Gradio

> Projet académique, module *Natural Language Processing*, filière Sciences des Données, Big Data & Intelligence Artificielle, novembre 2026.

![Interface Gradio : entités surlignées et type de document prédit](assets/interface-gradio.png)

## Fonctionnement

```
Texte brut
  └─► découpage en phrases et en mots
        └─► CamemBERT fine-tuné (étiquetage BIO)
              └─► entités : DATE · ORG · MONTANT · PER
                    └─► caractéristiques (comptages, sac d'entités, texte)
                          └─► régression logistique
                                └─► type : contrat_licence | facture | rapport_etude | article_scientifique
                                      └─► rapport HTML + interface Gradio
```

## Données

| Jeu | Rôle | Contenu |
|---|---|---|
| **Synthétique** | entraînement, validation, test | 1 460 documents générés par gabarits et annotés automatiquement en BIO ; le test n'utilise que des noms jamais vus à l'entraînement |
| **WikiANN fr** ([Hugging Face](https://huggingface.co/datasets/unimelb-nlp/wikiann)) | entraînement, validation, test | 6 000 / 1 000 / 2 000 phrases réelles ; `PER` et `ORG` conservés, `LOC` → `O` |
| **Manuel : développement** | analyse d'erreurs | 12 documents réalistes rédigés et annotés à la main |
| **Manuel : test final** | évaluation uniquement | 28 documents réalistes, jamais utilisés pendant la conception |

## Méthodologie

- **NER :** fine-tuning de [`camembert-base`](https://huggingface.co/almanach/camembert-base) (alignement des étiquettes sur le premier sous-mot). Deux configurations comparées, *synthétique seul* et *synthétique + WikiANN*, chacune avec **3 graines aléatoires**. Le modèle final est choisi **sur la validation uniquement** (synthétique + WikiANN).
- **Classification :** régression logistique sur 4 jeux de caractéristiques (comptages d'entités, sac d'entités, texte TF-IDF, combinaison), évaluée avec les entités **prédites** par le NER.
- **Évaluation :** F1 au niveau des entités (`seqeval`), moyenne ± écart-type sur les graines, intervalles de confiance à 95 % par bootstrap sur le test manuel.

## Résultats

**NER : F1 entités (moyenne ± écart-type sur 3 graines)**

| Modèle | Test synthétique | Test WikiANN (PER/ORG) | Test manuel final (28 docs) |
|---|---|---|---|
| CamemBERT, synthétique seul | 1,000 ± 0,000 | 0,527 ± 0,004 | 0,897 ± 0,005 |
| **CamemBERT, synthétique + WikiANN** | 1,000 ± 0,000 | **0,852 ± 0,004** | **0,947 ± 0,009** |

Le modèle final (synthétique + WikiANN, graine 44) atteint **F1 = 0,954** sur le test manuel final (précision 0,933, rappel 0,977).

![Comparaison des modèles NER](assets/ner-comparison.png)

**Classification : accuracy sur le test manuel final (28 documents, IC 95 % bootstrap)**

| Caractéristiques | Test synthétique | Test manuel final |
|---|---|---|
| A : comptages d'entités | 0,650 | 0,607 [0,43 ; 0,79] |
| B : comptages + sac d'entités | 0,927 | 0,714 [0,54 ; 0,86] |
| C : texte complet (TF-IDF) | 1,000 | 0,929 [0,82 ; 1,00] |
| **D : entités + texte** | 1,000 | **0,964 [0,89 ; 1,00]** |

![Classification sur le test manuel final](assets/classification-comparison.png)

**À retenir**
- Le score parfait sur les données synthétiques cachait un sur-apprentissage aux gabarits : sur de vraies phrases, le modèle entraîné sans WikiANN tombe à 0,527. L'ajout de WikiANN fait gagner **+32,5 points**, et +5 points sur les documents réalistes, des écarts stables sur 3 graines.
- Les entités seules généralisent mal à des documents indépendants (0,714). Combinées au texte, elles classent correctement **27 documents réalistes sur 28**.

Discussion complète, résultats par type d'entité, analyse d'erreurs et limites : [docs/results.md](docs/results.md). Exemples de rapports générés : [examples/](examples/).

## Installation

Python 3.10 ou 3.11. Un GPU CUDA est conseillé pour le fine-tuning.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell : .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Utilisation

```bash
python train.py                     # fine-tune CamemBERT (synthétique + WikiANN, graine 44) et entraîne les classifieurs
python evaluate.py --reports        # métriques dans outputs/metrics.json + 40 rapports HTML
python app.py --classifier D        # interface Gradio en local (B : entités seules, D : entités + texte)
```

- `train.py` télécharge CamemBERT et WikiANN (connexion Internet nécessaire) et enregistre les modèles dans `models/`. Il reproduit la configuration retenue, sans refaire la comparaison des 6 modèles : pour celle-ci, exécuter le [notebook](notebooks/Projet4_NLP_Extraction_Classification.ipynb) (Google Colab avec GPU conseillé).
- `python train.py --classifiers-only` entraîne uniquement les classifieurs, en quelques secondes et sans GPU.
- L'application traite du texte brut, pas des PDF.

## Tests

```bash
python -m pytest -q
```

Les tests couvrent la génération des données, la conversion BIO du corpus manuel, la classification, l'analyse de bout en bout et les rapports HTML. Ils n'ont besoin ni de GPU ni du téléchargement d'un modèle.

## Structure

```
├── app.py                  # interface Gradio
├── train.py                # entraînement du modèle final et des classifieurs
├── evaluate.py             # évaluation et rapports HTML
├── nlp_document/
│   ├── synthetic.py        # génération du corpus synthétique annoté (BIO)
│   ├── manual.py           # 40 documents annotés à la main, conversion BIO
│   ├── ner.py              # WikiANN, fine-tuning et inférence CamemBERT
│   ├── classifier.py       # caractéristiques et régression logistique
│   ├── pipeline.py         # analyse d'un texte brut de bout en bout
│   └── reporting.py        # rapport HTML
├── notebooks/              # notebook des expériences (avec résultats)
├── docs/results.md         # discussion des résultats et limites
├── assets/                 # graphiques et capture de l'interface
├── examples/               # rapports HTML générés par le notebook
├── tests/                  # tests unitaires
└── requirements.txt
```

## Limites

Corpus synthétique et manuel de taille limitée (les 40 documents réalistes ont été rédigés par nous, pas collectés en entreprise), bruit d'annotation de WikiANN, quatre types d'entités seulement, séquences longues tronquées, pas de traitement des PDF. Détails et pistes d'amélioration dans [docs/results.md](docs/results.md).

## Auteurs

Projet réalisé en binôme dans le cadre du module NLP : **SOMDA Mwingoum Yanis Fadel** et **KOUMA Lassana**.

## Licence

Code sous licence [MIT](LICENSE). CamemBERT et WikiANN restent soumis à leurs propres licences.
