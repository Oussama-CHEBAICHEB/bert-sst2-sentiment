# Fine-tuning de BERT pour la classification de sentiment (SST-2)

Projet de cours, à rendre le **29 novembre 2026**.

## Objectif

1. Fine-tuner `bert-base-uncased` sur **SST-2** (sentiment binaire : négatif / positif).
2. Produire un reporting de performance.
3. Comparer BERT à une baseline **TF-IDF + régression logistique**.

## Résultats

Auteurs : CHEBAICHEB, BOULEZHAR, BAGHDAD — cours de NLP.

| Validation SST-2 (872 phrases) | TF-IDF + LogReg | BERT (`bert-base-uncased`) |
|---|---|---|
| Accuracy | 81,9 % | **92,9 %** |
| F1 macro | 0,818 | **0,929** |
| Paramètres | 73 k | 109,5 M |
| Entraînement | 2,5 s (CPU) | 9,2 min (GPU, pic 2,24 Go) |
| Latence unitaire | 0,54 ms | 15,3 ms |

- Différence significative (test de McNemar, p ≈ 9 × 10⁻¹⁵).
- BERT gagne surtout sur les phrases avec négation (+15 points) et les phrases longues (+17 points au-delà de 30 mots).
- Rapport complet : [`report/rapport.md`](report/rapport.md) ; notebook exécuté : [`notebooks/bert_sst2.ipynb`](notebooks/bert_sst2.ipynb).

![Comparaison des matrices de confusion](outputs/figures/07_confusion_matrices_comparaison.png)

## Protocole

| Split | Taille | Rôle |
|---|---|---|
| train (95 %) | 63 981 | entraînement des deux modèles |
| held-out (5 %, stratifié, `random_state=42`) | 3 368 | réglage : choix du meilleur epoch de BERT, contrôle de la baseline |
| validation officielle | 872 | **évaluation finale uniquement**, la même pour les deux modèles |
| test officiel | 1 821 | non utilisé (labels = -1) |

La seed vaut 42 partout. Les hyperparamètres sont centralisés dans `src/config.py`.

## Structure

```
bert_sst2/
├── README.md
├── requirements.txt          # versions de l'environnement deep_learning/.venv
├── data/
│   ├── sst2/                 # DatasetDict (save_to_disk) : source principale
│   └── sst2_{train,validation,test}.parquet   # copie de secours
├── notebooks/
│   └── bert_sst2.ipynb       # LIVRABLE PRINCIPAL
├── src/
│   ├── config.py             # seed, chemins, hyperparamètres
│   ├── data.py               # chargement local + split held-out
│   ├── baseline.py           # TF-IDF + LogReg (GridSearchCV)
│   ├── train_bert.py         # fine-tuning BERT (Trainer)
│   └── analysis.py           # métriques, McNemar, analyse des erreurs, figures
├── outputs/
│   ├── figures/              # PNG
│   ├── predictions/          # CSV des prédictions sur la validation
│   ├── models/               # checkpoints BERT (ignorés par git)
│   └── *.json / *.csv        # métriques, tableau comparatif, McNemar
└── report/
    └── rapport.md            # rapport final (résultats, analyse, conclusion)
```

## Environnement

On utilise le venv existant : `C:\Users\oussa\Desktop\deep_learning\.venv`
(Python 3.12.10, torch 2.11.0+cu128, GPU RTX 5060 Laptop, 8 Go).

Pour l'activer dans PowerShell :

```powershell
& "C:\Users\oussa\Desktop\deep_learning\.venv\Scripts\Activate.ps1"
```

Si PowerShell bloque le script d'activation, exécuter une fois
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, ou appeler directement l'interpréteur
`C:\Users\oussa\Desktop\deep_learning\.venv\Scripts\python.exe`.

Le kernel Jupyter **« Python (deep_learning) »** pointe déjà sur ce venv.

## Ordre d'exécution

### Option A : notebook (livrable principal)

```powershell
cd C:\Users\oussa\Desktop\bert_sst2
& "C:\Users\oussa\Desktop\deep_learning\.venv\Scripts\python.exe" -m jupyter lab notebooks/bert_sst2.ipynb
```

Choisir le kernel **Python (deep_learning)**, puis *Run All*. On peut aussi ouvrir le notebook dans
VS Code et choisir le même kernel.

- Au premier lancement, les poids de `bert-base-uncased` (environ 440 Mo) sont téléchargés depuis le Hub.
- Le fine-tuning prend environ 10 à 20 min sur la RTX 5060, et la baseline quelques minutes sur CPU.
- Après un redémarrage du kernel, le modèle sauvegardé dans `outputs/models/bert_best/` est
  rechargé automatiquement. Pour ré-entraîner, mettre `FORCE_RETRAIN = True`.

### Option B : ligne de commande (même expérience)

Depuis la racine `bert_sst2/`, avec l'environnement activé :

```powershell
python -m src.data          # (facultatif) vérifie le chargement et les splits
python -m src.baseline      # baseline -> outputs/predictions/baseline_validation_predictions.csv
python -m src.train_bert    # BERT     -> outputs/predictions/bert_validation_predictions.csv
python -m src.analysis      # comparaison, McNemar, analyse des erreurs, figures
```

Options de `train_bert` : `--model-name distilbert-base-uncased`, `--epochs 2`, `--batch-size 16`,
`--no-train` (recharger le meilleur modèle sauvegardé et seulement évaluer).

Le notebook et les scripts écrivent dans les mêmes fichiers et au même format :
`src.analysis` fonctionne donc aussi sur les sorties du notebook.

## Données

Le dataset `stanfordnlp/sst2` est déjà téléchargé dans `data/`. Pour le re-télécharger :

```python
from datasets import load_dataset
load_dataset("stanfordnlp/sst2").save_to_disk("data/sst2")
```

## Compatibilité transformers

Le code tourne avec transformers 5.x (installé : 5.24.1) comme avec la 4.x :
- `eval_strategy` remplace l'ancien `evaluation_strategy` ;
- en 5.x, `warmup_ratio` n'existe plus : on passe `warmup_steps=0.1`, qu'un flottant dans [0, 1) fait interpréter comme un ratio ;
- `processing_class` remplace `tokenizer` dans `Trainer`.
