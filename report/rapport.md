# Fine-tuning de BERT pour la classification de sentiment sur SST-2

**Auteurs :** CHEBAICHEB, BOULEZHAR, BAGHDAD
**Cours :** NLP
**Date :** 29 novembre 2026

---

## 1. Introduction

L'analyse de sentiment consiste à déterminer automatiquement si un texte exprime une opinion positive
ou négative. Les approches classiques représentent le texte comme un « sac de mots » (TF-IDF) et
apprennent un classifieur linéaire : elles sont rapides et interprétables, mais ignorent l'ordre des mots
et donc une grande partie de la structure de la phrase (négation, contraste, ironie). Les modèles de
langue pré-entraînés comme BERT apprennent au contraire des représentations contextuelles sur de très
grands corpus, puis sont adaptés (fine-tunés) à la tâche visée avec peu de données annotées : c'est le
principe du *transfer learning*.

Ce projet fine-tune `bert-base-uncased` sur le Stanford Sentiment Treebank binaire (SST-2) et le compare
à une baseline TF-IDF + régression logistique, évaluées sur exactement les mêmes données. Nous cherchons
à répondre à trois questions : (1) quel gain de performance apporte BERT ? (2) à quel coût (nombre de
paramètres, temps d'entraînement, latence) ? (3) sur quels types de phrases BERT fait-il mieux, ou moins
bien, que la baseline ?

## 2. Données

- Dataset : Stanford Sentiment Treebank binaire (`stanfordnlp/sst2`, benchmark GLUE), critiques de films
  en anglais, labels 0 = négatif, 1 = positif.
- Tailles : train 67 349, validation 872, test 1 821 (labels masqués à -1, donc non utilisé).
- Équilibre des classes : le train (et le held-out, stratifié) contient **55,8 % de positifs / 44,2 % de
  négatifs** ; la validation est quasiment équilibrée (**50,9 % / 49,1 %**). Le léger déséquilibre du train
  justifie de suivre le F1 macro en plus de l'accuracy.
  ![Équilibre des classes](../outputs/figures/01_equilibre_classes.png)
- Longueur des phrases : médiane train = **7** mots, médiane validation = **19** mots ;
  **27,5 %** des exemples du train ont 3 mots ou moins (fragments de phrases), contre 0,3 % en validation.
  ![Longueurs](../outputs/figures/02_longueurs_train_vs_validation.png)
- Conséquence : le train de SST-2 contient non seulement des phrases complètes mais aussi tous les
  sous-syntagmes annotés de l'arbre syntaxique (« wannabe », « tasty and sweet », « a glimmer »…), alors que
  la validation ne contient que des phrases complètes. Il existe donc un **décalage de distribution**
  entre l'entraînement et l'évaluation : un modèle qui a surtout appris à reconnaître des mots ou expressions
  isolés est désavantagé sur des phrases longues où le sentiment dépend de la composition. Ce décalage
  explique une partie importante des résultats de la baseline (section 4).

## 3. Protocole expérimental

| Split | Taille | Rôle |
|---|---|---|
| train (95 %) | 63 981 | entraînement |
| held-out (5 %, stratifié, seed 42) | 3 368 | réglage (choix du meilleur epoch BERT) |
| validation | 872 | évaluation finale, commune aux deux modèles |

- Seed : 42 (Python, NumPy, PyTorch, Transformers).
- Matériel : NVIDIA RTX 5060 Laptop (8 Go), CUDA 12.8, PyTorch 2.11, Transformers 5.24.
- Métriques : accuracy, F1 macro, précision et rappel par classe ; coût = nombre de paramètres,
  temps d'entraînement, latence d'inférence (par lot de 64 et unitaire).
- Significativité : test de McNemar sur les prédictions appariées.

La validation officielle n'est utilisée **qu'une seule fois**, pour l'évaluation finale : tous les choix
(hyperparamètres de la baseline, epoch retenu pour BERT) sont faits sur le held-out ou par validation
croisée, ce qui évite de sur-ajuster les modèles à l'ensemble d'évaluation.

## 4. Baseline : TF-IDF + régression logistique

- Pipeline : `TfidfVectorizer(sublinear_tf=True, min_df=2)` + `LogisticRegression(max_iter=2000)`.
- Recherche : GridSearchCV (cv=3) sur `ngram_range` ∈ {(1,1), (1,2)} et `C` ∈ {0.5, 1, 2, 5, 10}.
- Meilleurs paramètres : `ngram_range` = **(1, 2)**, `C` = **10** (accuracy CV = **0,916**).
- Temps : recherche = **29,3** s, ré-entraînement final = **2,5** s.

| Métrique (validation) | Valeur |
|---|---|
| Accuracy | **0,819** |
| F1 macro | **0,818** |
| Accuracy held-out | 0,923 |

![Matrice de confusion baseline](../outputs/figures/03_baseline_confusion_matrix.png)

Termes les plus influents :
![Top features](../outputs/figures/04_baseline_top_features.png)

**Interprétation.** Les bigrammes améliorent nettement la baseline (0,916 contre 0,898 en CV avec les seuls
unigrammes), et la grille choisit la régularisation la plus faible (C = 10, borne de la grille) : le modèle
profite de beaucoup de caractéristiques fines. Les coefficients sont très lisibles : les termes positifs
(« good », « beautiful », « fascinating », « hilarious ») et négatifs (« lacks », « bad », « mess »,
« worst », « dull ») correspondent à l'intuition. Plus intéressant, plusieurs des termes les plus positifs
sont des **négations locales** capturées par les bigrammes : « not bad », « not too », « never dull »,
« not half », « half bad ». À l'inverse, « not », « no », « nothing », « neither » ou « too » pris seuls
sont parmi les plus négatifs. Le modèle ne « comprend » donc pas la négation : il mémorise quelques
expressions figées de deux mots, et tout mot de négation éloigné du mot qu'il modifie pousse
mécaniquement vers le négatif.

La limite principale du sac de mots apparaît dans l'écart entre held-out (0,923) et validation (0,819) :
**−10,5 points**. Le held-out, tiré du train, contient la même proportion de fragments courts, sur lesquels
la classification mot à mot fonctionne bien ; la validation ne contient que des phrases complètes, où le
sentiment résulte de la combinaison des mots. La matrice de confusion montre aussi une asymétrie : le
rappel des négatifs n'est que de 0,766 (100 critiques négatives sur 428 classées positives), contre 0,869
pour les positifs. Les critiques négatives contiennent souvent des mots positifs contredits ou nuancés
(« designed to provide a mix of smiles and tears… instead provokes… yawns »), que le modèle linéaire
ne peut pas pondérer correctement.

## 5. BERT

- Modèle : `bert-base-uncased` (**109,5** M paramètres), tête de classification à 2 classes.
- Tokenisation : WordPiece, `max_length=64` (**0 %** des phrases de validation tronquées ; médiane 24 tokens,
  maximum 55 ; 0,01 % du train), padding dynamique.
- Entraînement : lr 2e-5, batch 32, 3 epochs, warmup 10 %, weight decay 0.01, fp16, AdamW (par défaut).
- Sélection : meilleur epoch selon l'accuracy du held-out, ici epoch **3**.
- Temps d'entraînement : **9,2** min (549,5 s, 6 000 steps) ; pic mémoire GPU : **2,24** Go
  (sur 8 Go disponibles, grâce au fp16 et à `max_length=64`).

| Epoch | Loss train (moyenne) | Loss held-out | Accuracy held-out | F1 macro held-out |
|---|---|---|---|---|
| 1 | 0,254 | **0,196** | 0,936 | 0,935 |
| 2 | 0,114 | 0,229 | 0,944 | 0,943 |
| 3 | 0,070 | 0,233 | **0,948** | **0,947** |

![Courbes d'apprentissage](../outputs/figures/05_bert_courbes_apprentissage.png)

| Métrique (validation) | Valeur |
|---|---|
| Accuracy | **0,929** |
| F1 macro | **0,929** |
| Accuracy held-out (epoch retenu) | 0,948 |

![Matrice de confusion BERT](../outputs/figures/06_bert_confusion_matrix.png)

**Dynamique d'apprentissage.** BERT converge très vite : dès la fin du premier epoch, il atteint 93,6 %
sur le held-out, déjà bien au-dessus de la baseline. La loss d'entraînement continue ensuite de baisser
fortement (0,254 → 0,070), tandis que la **loss du held-out remonte** (0,196 → 0,233) alors que son accuracy
progresse encore légèrement (93,6 % → 94,8 %). Ce comportement est la signature d'un **début de
sur-apprentissage sur la confiance** plutôt que sur les décisions : le modèle classe correctement un peu
plus d'exemples, mais devient très (trop) confiant sur ceux qu'il rate, et la log-loss pénalise fortement
ces erreurs confiantes (voir section 7.4). Le critère de sélection étant l'accuracy, c'est l'epoch 3 qui est
retenu ; avec un critère sur la loss, on aurait gardé l'epoch 1. Un nombre d'epochs plus élevé ne semble
pas utile.

Contrairement à la baseline, BERT perd peu entre held-out et validation (94,8 % → 92,9 %, **−1,9 point**) :
ses représentations contextuelles, pré-entraînées sur des phrases complètes, généralisent bien des
fragments du train aux phrases longues de la validation. Ses erreurs sont aussi plus équilibrées entre les
classes (rappel 0,916 pour les négatifs, 0,941 pour les positifs), avec la même légère tendance que la
baseline à sur-prédire la classe positive, majoritaire dans le train.

## 6. Comparaison

| | TF-IDF + LogReg | BERT |
|---|---|---|
| Accuracy | 0,819 | **0,929** |
| F1 macro | 0,818 | **0,929** |
| Précision négatif | 0,850 | **0,938** |
| Rappel négatif | 0,766 | **0,916** |
| Précision positif | 0,794 | **0,921** |
| Rappel positif | 0,869 | **0,941** |
| Nombre de paramètres | **73 185** | 109 483 778 |
| Temps d'entraînement | **2,5** s (CPU) ; 29,3 s avec la recherche | 549,5 s (GPU) |
| Latence par lot (ms/phrase) | **0,052** (CPU) | 0,623 (GPU) |
| Latence unitaire (ms) | **0,54** (CPU) | 15,3 (GPU) |

![Matrices de confusion](../outputs/figures/07_confusion_matrices_comparaison.png)

**Test de McNemar**

| | baseline juste | baseline fausse |
|---|---|---|
| BERT juste | 687 | 123 |
| BERT faux | 27 | 35 |

Statistique = **60,17** (χ² avec correction de continuité), p-value = **8,7 × 10⁻¹⁵**, donc la différence
est **significative au seuil de 5 %** (et bien au-delà) : on rejette l'hypothèse que les deux modèles ont le
même taux d'erreur.

**Compromis performance / coût.** BERT réduit le taux d'erreur de **18,1 % à 7,1 %**, soit environ
**2,5 fois moins d'erreurs**, et l'amélioration porte sur toutes les métriques, en particulier le rappel des
négatifs (+15 points). Ce gain a un coût important : environ **1 500 fois plus de paramètres** (438 Mo sur
disque contre moins d'1 Mo), un entraînement de 9 minutes sur GPU contre quelques secondes sur CPU, et une
inférence **12 fois plus lente par lot et 28 fois plus lente en unitaire**, alors même que BERT dispose
d'un GPU et la baseline non. Ces temps ne sont pas mesurés sur le même matériel : sur CPU, l'écart de
latence de BERT serait encore bien plus grand. Le choix dépend donc de l'usage : pour un traitement de
masse à faible coût ou sur du matériel contraint, la baseline reste une option crédible (82 % d'accuracy
pour un coût quasi nul) ; dès que la qualité compte, en particulier sur des phrases longues ou nuancées,
BERT est nettement supérieur, et 15 ms par phrase restent compatibles avec un usage interactif.

## 7. Analyse des erreurs

### 7.1 Recouvrement des erreurs
- Les deux justes : **687** ; BERT seul juste : **123** ; baseline seule juste : **27** ; les deux faux : **35**.

Les erreurs de BERT (62) sont en grande partie **incluses** dans celles de la baseline : 35 des 62 phrases
mal classées par BERT le sont aussi par la baseline. Ces 35 phrases forment un « noyau dur » : ironie,
comparaisons, sentiment implicite ou labels discutables (section 7.4). À l'inverse, BERT corrige 123 des
158 erreurs de la baseline (78 %).

### 7.2 Phénomènes linguistiques

| Sous-ensemble | n | Acc. baseline | Acc. BERT |
|---|---|---|---|
| Avec négation | 164 | 0,732 | **0,884** |
| Sans négation | 708 | 0,839 | **0,939** |
| Avec contraste (but) | 108 | 0,778 | **0,907** |
| Sans contraste | 764 | 0,825 | **0,932** |

![Négation / contraste](../outputs/figures/09_accuracy_negation_contraste.png)

La négation est le phénomène le plus difficile pour les deux modèles, mais à des degrés très différents :
la baseline perd **10,7 points** sur les phrases avec négation (83,9 % → 73,2 %), BERT n'en perd que
**5,5** (93,9 % → 88,4 %). L'écart BERT − baseline passe ainsi de 10,0 points sans négation à
**15,2 points avec négation**. Même constat, moins marqué, pour le contraste : la baseline perd 4,7 points
avec « but », BERT 2,5 points. C'est cohérent avec les coefficients de la section 4 : la baseline ne gère la
négation que via quelques bigrammes figés, alors que l'attention de BERT permet de relier un mot de
négation ou une conjonction de contraste au segment qu'ils modifient, même à distance (« a taut
psychological thriller that does n't waste a moment… », positif, bien classé par BERT, 0,11 pour la
baseline). Ces sous-ensembles restent toutefois petits (108 à 164 phrases) et définis par mots-clés, donc
les écarts sont à interpréter avec prudence.

### 7.3 Longueur des phrases
![Accuracy par longueur](../outputs/figures/10_accuracy_par_longueur.png)

| Longueur (mots) | n | Acc. baseline | Acc. BERT | Écart |
|---|---|---|---|---|
| 1-10 | 152 | 0,875 | 0,941 | +6,6 |
| 11-20 | 340 | 0,829 | 0,932 | +10,3 |
| 21-30 | 275 | 0,796 | 0,916 | +12,0 |
| 31+ | 105 | 0,762 | 0,933 | **+17,1** |

L'accuracy de la baseline **décroît régulièrement avec la longueur** (87,5 % → 76,2 %) : plus la phrase est
longue, plus elle mêle des mots de polarités opposées, et plus la somme pondérée des mots devient un
mauvais résumé du sentiment global. BERT est au contraire **stable** (entre 91,6 % et 94,1 % selon la
tranche), de sorte que l'écart entre les deux modèles est presque trois fois plus grand sur les phrases de
plus de 30 mots que sur les phrases courtes. C'est là que la modélisation du contexte apporte le plus, et
c'est aussi la conséquence directe du décalage train / validation décrit en section 2.

### 7.4 Erreurs confiantes de BERT et exemples commentés
![Confiance BERT](../outputs/figures/11_bert_confiance.png)

Les erreurs de BERT sont **très confiantes** : sur ses 62 erreurs, **46 ont une confiance supérieure à
0,9**, et sa confiance moyenne est de 0,904 sur les erreurs contre 0,986 sur les bonnes réponses. Les
probabilités du modèle sont donc mal calibrées : une confiance élevée ne garantit pas une bonne réponse,
ce qui rejoint la remontée de la loss du held-out observée en section 5.

| Phrase | Label | Baseline (P(pos)) | BERT (P(pos)) | Explication |
|---|---|---|---|---|
| *the lower your expectations , the more you 'll enjoy it .* | négatif | positif (0,85) | positif (0,999) | Ironie en construction comparative : aucun mot négatif explicite, « enjoy » domine pour les deux modèles. |
| *it 's somewhat clumsy and too lethargically paced -- but its story […] offers a solid build-up , a terrific climax , and some nice chills along the way .* | négatif | positif (0,72) | positif (0,999) | Après « but », la phrase est majoritairement positive : le label négatif est discutable ; BERT applique la règle habituelle « ce qui suit *but* l'emporte ». |
| *you wo n't like roger , but you will quickly recognize him .* | négatif | positif (0,79) | positif (0,998) | Sentiment implicite : la seconde partie est neutre (« recognize ») ; BERT associe la structure « négation…, but… » à un retournement positif. |
| *i do n't mind having my heartstrings pulled , but do n't treat me like a fool .* | négatif | négatif (0,16) | positif (0,98) | Cas où la baseline a raison : « fool » pèse lourd pour elle, tandis que BERT sur-interprète « do n't mind » comme positif. |
| *a taut psychological thriller that does n't waste a moment of its two-hour running time .* | positif | négatif (0,11) | positif (0,999) | Négation d'un mot négatif (« does n't waste ») à distance : impossible à capter par le sac de mots, bien traité par BERT. |
| *a painfully funny ode to bad behavior .* | positif | négatif (0,13) | positif (0,996) | « painfully » et « bad » sont négatifs isolément, mais positifs en contexte (« painfully funny ») : BERT compose le sens. |
| *as unseemly as its title suggests .* | positif | négatif (0,08) | négatif (0,002) | Les deux modèles se trompent, avec une très forte confiance : le label positif semble lui-même contestable. |

Ces exemples montrent trois sources d'erreurs : l'**ironie et le sentiment implicite**, que même BERT ne
capte pas ; les **structures de contraste** où la règle « la fin l'emporte » ne s'applique pas ; et du
**bruit d'annotation** dans SST-2, qui borne l'accuracy atteignable.

## 8. Conclusion et limites

- Résumé des résultats : le fine-tuning de `bert-base-uncased` sur SST-2 atteint **92,9 %** d'accuracy
  (F1 macro 0,929) sur la validation, contre **81,9 %** pour la baseline TF-IDF + régression logistique,
  soit **+11 points** et 2,5 fois moins d'erreurs, une différence très significative (McNemar,
  p ≈ 9 × 10⁻¹⁵). Le gain est le plus fort sur les phrases longues (+17 points au-delà de 30 mots) et sur les
  phrases contenant une négation (+15 points), c'est-à-dire là où le sentiment dépend de la composition des
  mots plutôt que des mots isolés. Il a un coût élevé : 1 500 fois plus de paramètres, un GPU pour
  l'entraînement, une inférence 12 à 28 fois plus lente. BERT reste enfin trop confiant dans ses erreurs.
- Limites :
  - une seule seed, donc pas de mesure de la variance entre exécutions ;
  - hyperparamètres de BERT fixés, sans recherche ;
  - validation de seulement 872 phrases (intervalle de confiance à 95 % de l'accuracy d'environ
    ±**1,7** point pour BERT et ±**2,6** points pour la baseline) ;
  - décalage train (fragments) / validation (phrases complètes) ;
  - comparaison des coûts sur du matériel différent (GPU vs CPU) ;
  - heuristiques simples pour la négation et le contraste (mots-clés) ;
  - sélection de l'epoch sur l'accuracy, alors que la loss du held-out indiquait l'epoch 1.
- Pistes : DistilBERT (deux fois plus petit, pour réduire la latence) ou RoBERTa (souvent plus précis) ;
  plusieurs seeds pour estimer la variance ; recherche d'hyperparamètres (learning rate, nombre d'epochs) ;
  **calibration des probabilités** par *temperature scaling* sur le held-out, pour corriger la
  sur-confiance mise en évidence en section 7.4 ; méthodes d'explicabilité (Integrated Gradients) pour
  vérifier quels mots guident les décisions de BERT sur les phrases avec négation.
