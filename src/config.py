"""Configuration centrale du projet : seed, chemins et hyperparamètres.

Tous les scripts de src/ et le notebook lisent leurs paramètres ici, afin que
la ligne de commande et le notebook produisent exactement la même expérience.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Reproductibilité
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Chemins (relatifs à la racine du projet, quel que soit le dossier courant)
# --------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATASET_DIR = DATA_DIR / "sst2"              # DatasetDict sauvegardé avec save_to_disk
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
MODELS_DIR = OUTPUTS_DIR / "models"
BERT_CHECKPOINTS_DIR = MODELS_DIR / "bert_checkpoints"   # checkpoints du Trainer
BERT_BEST_DIR = MODELS_DIR / "bert_best"                 # meilleur modèle + tokenizer
METRICS_DIR = OUTPUTS_DIR                                 # fichiers JSON de métriques

# Fichiers produits (partagés entre notebook et scripts)
BASELINE_PRED_FILE = PREDICTIONS_DIR / "baseline_validation_predictions.csv"
BERT_PRED_FILE = PREDICTIONS_DIR / "bert_validation_predictions.csv"
BASELINE_METRICS_FILE = METRICS_DIR / "baseline_metrics.json"
BERT_METRICS_FILE = METRICS_DIR / "bert_metrics.json"
BERT_LOG_HISTORY_FILE = METRICS_DIR / "bert_log_history.json"

# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------
DATASET_NAME = "stanfordnlp/sst2"
TEXT_COL = "sentence"
LABEL_COL = "label"
LABEL_NAMES = ["negative", "positive"]   # 0 = négatif, 1 = positif
HELDOUT_SIZE = 0.05                      # part du train réservée au réglage (stratifiée)

# --------------------------------------------------------------------------
# Baseline TF-IDF + régression logistique
# --------------------------------------------------------------------------
BASELINE_PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.5, 1, 2, 5, 10],
}
BASELINE_CV = 3

# --------------------------------------------------------------------------
# BERT
# --------------------------------------------------------------------------
MODEL_NAME = "bert-base-uncased"
# MODEL_NAME = "distilbert-base-uncased"   # option plus légère (~2x plus rapide, ~66M paramètres)
MAX_LENGTH = 64
LEARNING_RATE = 2e-5
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 64
NUM_EPOCHS = 3
WARMUP_RATIO = 0.1
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 50          # fréquence de log de la loss d'entraînement (courbes)

# --------------------------------------------------------------------------
# Mesure de latence d'inférence
# --------------------------------------------------------------------------
LATENCY_SINGLE_N = 200      # nb de phrases prédites une par une (latence unitaire)


def ensure_dirs() -> None:
    """Crée les dossiers de sortie s'ils n'existent pas."""
    for d in (FIGURES_DIR, PREDICTIONS_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Fixe toutes les graines aléatoires (python, numpy, torch si disponible)."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device() -> str:
    """Retourne 'cuda' si un GPU est disponible, sinon 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
