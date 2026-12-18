# Résultats détaillés

Ce document reprend la discussion du [notebook](../notebooks/Projet4_NLP_Extraction_Classification.ipynb) (sections 6 et 7). Tous les chiffres proviennent de son exécution sur Google Colab (GPU T4).

![Comparaison NER](../assets/ner-comparison.png)

![Classification](../assets/classification-comparison.png)

![Matrices de confusion](../assets/confusion-matrices.png)

## Résultats et discussion

### 1 Extraction d'entités (NER)

**F1 entités, moyenne ± écart-type sur 3 graines :**

| Modèle | Val. WikiANN | Test synthétique | Test WikiANN (PER/ORG) | Dev manuel (12) | **Test manuel final (28)** |
|---|---|---|---|---|---|
| NER-synth | 0,535 ± 0,007 | 1,000 ± 0,000 | 0,527 ± 0,004 | 0,913 ± 0,007 | 0,897 ± 0,005 |
| **NER-mix** | **0,880 ± 0,008** | 1,000 ± 0,000 | **0,852 ± 0,004** | **0,969 ± 0,009** | **0,947 ± 0,009** |

**F1 par type d'entité sur le test manuel final (moyenne sur 3 graines) :**

| Modèle | DATE | ORG | MONTANT | PER |
|---|---|---|---|---|
| NER-synth | 0,933 | 0,893 ± 0,016 | 0,827 ± 0,032 | 0,949 |
| **NER-mix** | **0,996** | 0,883 ± 0,037 | **0,972** | **0,956** |

**1. Le test synthétique ne mesure rien d'utile.** Les 6 modèles y obtiennent un F1 parfait (1,000), comme sur la validation synthétique. Une fois la structure des gabarits apprise, la tâche est triviale. C'est pourquoi nous avons ajouté une validation sur de vraies phrases (WikiANN) pour choisir le modèle.

**2. WikiANN corrige le sur-apprentissage aux données synthétiques.** Sur de vraies phrases de Wikipédia, NER-synth plafonne à **0,527** contre **0,852** pour NER-mix, soit **+32,5 points**. L'écart-type est très faible (≤ 0,008) : le résultat ne dépend pas de la graine aléatoire.

**3. Sur les 28 documents réalistes du test final, NER-mix est nettement meilleur : 0,947 contre 0,897 (+5 points).**
- L'écart est **robuste** : le moins bon des NER-mix (0,938) dépasse le meilleur des NER-synth (0,901), et l'écart est plus de 5 fois supérieur aux écarts-types.
- Le **bootstrap** (graine 42) donne des intervalles à 95 % de [0,849 ; 0,928] pour NER-synth et [0,910 ; 0,963] pour NER-mix. Ils se chevauchent légèrement, mais la constance de l'écart sur les 3 graines confirme la différence.
- Les gains les plus nets portent sur les **montants** (0,827 → 0,972) et les **dates** (0,933 → 0,996). WikiANN n'annote ni l'un ni l'autre : en exposant le modèle à des phrases plus variées, il l'aide à mieux délimiter les entités dans des formulations nouvelles.
- Les **organisations** ne progressent pas (0,893 → 0,883), avec une variance plus forte selon la graine (± 0,037). Le bruit d'annotation de WikiANN en est une explication probable : un exemple de l'échantillon WikiANN (*« Moteur à combustion contrôlée »* étiqueté `ORG`) montre que des concepts y sont parfois annotés comme organisations.

**4. Les corrections des gabarits ont généralisé.** Les erreurs observées sur le jeu de développement ont guidé l'ajout de titres, de noms de produits, de montants en lettres et de dates sans année dans les données d'entraînement. Le F1 du modèle final sur le développement (0,959) et sur le test final (0,954) sont **presque identiques**. Les corrections n'ont donc pas seulement « appris » les 12 documents de développement : elles s'appliquent à des documents jamais vus.

**Modèle final** (choisi sur la validation : critère moyen 0,940 pour NER-mix contre 0,768 pour NER-synth) : **NER-mix, graine 44**. Sur le test manuel final, il obtient un **F1 de 0,954** (précision 0,933, rappel 0,977). DATE est à 0,988, MONTANT à 0,976, PER à 0,947 et ORG à 0,917.

**Erreurs restantes** (10 phrases sur 161 dans le test final) :
1. **Lieux et titres d'œuvres pris pour des organisations** : *« Parc éolien de Tarfaya »*, *« rue Ibn Sina »*, les titres *« Nuit d'été »* et *« Racines »*. Ce sont des noms propres qui ne sont pas des organisations, et notre schéma n'a pas d'étiquette `LIEU`. C'est la principale cause des faux positifs `ORG` (précision 0,862).
2. **Frontières** : *« HT »* inclus dans le montant (*« 4 800 € HT »*), *« Fiduciaire »* oublié au début de *« Fiduciaire El Wafa »*, *« directrice des »* rattaché à la personne qui précède.
3. **Erreurs isolées** : l'année seule *« 2025 »* prise pour une organisation, et une personne coupée en deux (*« Pr »* et *« Abdelaziz Kettani »*).

### 2 Classification

| Configuration | Test synthétique | Dev manuel (12) | **Test manuel final (28)** | IC 95 % | F1 macro (28) |
|---|---|---|---|---|---|
| A : comptages d'entités | 0,650 | 0,583 | 0,607 | [0,43 ; 0,79] | 0,590 |
| B : comptages + sac d'entités | 0,927 | 0,833 | 0,714 | [0,54 ; 0,86] | 0,686 |
| C : texte complet (TF-IDF) | 1,000 | 1,000 | 0,929 | [0,82 ; 1,00] | 0,928 |
| **D : entités + texte complet** | 1,000 | 1,000 | **0,964** | **[0,89 ; 1,00]** | **0,964** |

*(entités prédites par le NER final ; les scores du test synthétique sont identiques avec les entités annotées, puisque le NER y est parfait)*

**1. Les entités seules fonctionnent sur nos données, mais généralisent mal.** Le modèle B atteint 0,927 sur le test synthétique, mais seulement **0,714 (20/28) sur les documents indépendants**, soit **21 points de moins**. C'est la mesure directe de la **circularité** évoquée dans les limites : B a appris les conventions de nommage que nous avions inventées pour chaque type (*SA*, *Software* pour les contrats ; *Consulting*, *Group* pour les rapports…). Les vrais documents ne suivent pas ces conventions (*« Régie Autonome des Transports de Rabat »*, *« Institut Opinions & Marchés »*, une université dans une facture).

**2. Le détail par classe le confirme** (modèle B, test final) :
- **factures** et **articles** : rappel de **1,000** (7/7 chacun). Leur signal est structurel et robuste : beaucoup de petits montants pour les factures ; beaucoup de personnes avec des titres (*Dr*, *Pr*) et des universités pour les articles ;
- **contrats** et **rapports** : rappel de **0,429** seulement (3/7 chacun). Ces deux types ont des profils d'entités proches (organisations, dates, montants moyens à élevés), et ce qui les distinguait dans nos données, c'est-à-dire le style des noms d'organisations, ne se retrouve pas dans de vrais documents.

**3. Le texte complet et la combinaison sont bien plus robustes.** C atteint 0,929 (26/28) et **D (entités + texte) 0,964 (27/28)**. Le vocabulaire (*« redevance »*, *« licencié »*, *« étude »*, *« enquête »*, *« TVA »*) est un signal plus fiable que les noms d'organisations. D fait légèrement mieux que C, mais les intervalles de confiance se chevauchent largement : avec 28 documents, on ne peut pas affirmer que les entités améliorent le texte seul, seulement qu'elles ne le dégradent pas.

**4. Les intervalles de confiance sont larges** (B : [0,54 ; 0,86]), ce qui rappelle que 28 documents restent un petit échantillon. L'écart entre B et D est cependant significatif : leurs intervalles ne se chevauchent pas.

**Conclusion classification :** classer un document **uniquement** à partir de ses entités (consigne du sujet) donne de bons résultats sur des documents proches des données d'entraînement, mais reste fragile sur des documents réels. **Combinées au texte (configuration D), les entités permettent de classer correctement 27 documents réalistes sur 28.** L'interface utilise le modèle B pour respecter la consigne ; en production, D serait préférable.

### 3 Bilan

- **NER :** le modèle final atteint un **F1 de 0,954 sur 28 documents réalistes jamais vus**. L'ajout de WikiANN est l'élément décisif : +32,5 points sur de vraies phrases et +5 points sur les documents réalistes, des écarts stables sur 3 graines.
- **Méthodologie :** le test synthétique (1,000 partout) aurait conduit à conclure, à tort, que le problème était résolu. Ce sont la validation WikiANN, la séparation développement/test, les graines multiples et le bootstrap qui ont permis une évaluation fiable.
- **Classification :** les entités seules atteignent 0,714 sur les documents réalistes, contre 0,964 lorsqu'elles sont combinées au texte. Les entités sont une représentation **compacte et interprétable**, mais elles doivent être complétées par le texte pour être fiables sur de vrais documents.

## Limites, améliorations et conclusion

**Limites**
- **Données d'entraînement** : les gabarits limitent le vocabulaire et les structures de phrases ; WikiANN apporte de la diversité mais seulement pour `PER`/`ORG`, avec une annotation automatique parfois approximative.
- **Circularité partielle** : les styles d'entités par type de document (universités pour les articles, SARL pour les factures…) ont été définis par nous ; le classifieur retrouve en partie nos propres choix de conception. Le test manuel final, rédigé indépendamment des gabarits et jamais utilisé pendant la conception, limite ce biais sans l'éliminer : ses documents ont été écrits par les mêmes auteurs.
- **Taille du test manuel** : 28 documents, c'est mieux qu'une dizaine mais cela reste peu ; les intervalles de confiance bootstrap quantifient cette incertitude.
- **Peu de types d'entités** : pas de lieux, adresses, numéros de contrat/facture, durées, pourcentages.
- **Documents courts** : les vrais contrats font plusieurs pages (au-delà de la limite de 512 tokens de CamemBERT par passage, il faudrait découper).
- **Pas de PDF** : l'entrée est du texte ; de vrais documents nécessiteraient une extraction PDF/OCR en amont.

**Améliorations possibles**
- Annoter des **documents réels** collectés auprès d'entreprises (par ex. avec *Label Studio* ou *Doccano*) et les mélanger aux données synthétiques.
- Ajouter des entités (`LIEU`, `REF`, `DUREE`) et des relations (*qui paie combien à qui*).
- Combiner règles (expressions régulières pour dates et montants) et modèle neuronal.
- Tester un modèle plus grand (`camembert-large`, `xlm-roberta`) ou un classifieur de documents fine-tuné.

**Conclusion**
Nous avons construit une chaîne complète d'extraction d'information et de classification : un jeu de données annoté en BIO complété par le dataset public **WikiANN**, un modèle **CamemBERT fine-tuné** (deux variantes comparées sur plusieurs graines et quatre jeux de test, dont 40 documents réalistes annotés à la main), un **classifieur** fondé sur les entités extraites, et une **interface Gradio** avec rapport HTML automatique.
