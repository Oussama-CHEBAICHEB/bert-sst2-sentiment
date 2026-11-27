"""Chargement de SST-2 depuis data/ (local) et création du split held-out.

Rappels :
- le split `test` de SST-2 n'a pas de labels (label = -1) : il n'est pas utilisé ;
- `validation` (872 phrases) sert UNIQUEMENT à l'évaluation finale, commune aux deux modèles ;
- un held-out stratifié de 5 % du train sert au réglage (sélection du meilleur epoch BERT).
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

try:  # import en tant que module (python -m src.xxx) ou depuis src/ directement
    from . import config
except ImportError:  # pragma: no cover
    import config  # type: ignore


def load_sst2_local() -> dict[str, pd.DataFrame]:
    """Charge les splits SST-2 depuis data/ sans accès réseau.

    Utilise le DatasetDict sauvegardé (data/sst2/) ; à défaut, les fichiers parquet.
    Retourne un dict {"train", "validation", "test"} de DataFrames
    avec les colonnes idx, sentence, label.
    """
    if config.DATASET_DIR.exists():
        from datasets import load_from_disk

        ds = load_from_disk(str(config.DATASET_DIR))
        return {split: ds[split].to_pandas() for split in ds}

    parquet_files = {s: config.DATA_DIR / f"sst2_{s}.parquet" for s in ("train", "validation", "test")}
    if all(p.exists() for p in parquet_files.values()):
        return {s: pd.read_parquet(p) for s, p in parquet_files.items()}

    raise FileNotFoundError(
        f"Dataset introuvable dans {config.DATA_DIR}. Voir README.md (section Données)."
    )


def make_splits(
    heldout_size: float = config.HELDOUT_SIZE, seed: int = config.SEED
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Retourne (train, heldout, validation).

    - train   : 95 % du train officiel, pour l'entraînement des deux modèles ;
    - heldout : 5 % stratifié du train officiel, pour le réglage ;
    - validation : split officiel de validation, évaluation finale uniquement.
    """
    splits = load_sst2_local()
    full_train = splits["train"]
    validation = splits["validation"].reset_index(drop=True)

    train, heldout = train_test_split(
        full_train,
        test_size=heldout_size,
        stratify=full_train[config.LABEL_COL],
        random_state=seed,
    )
    return train.reset_index(drop=True), heldout.reset_index(drop=True), validation


def class_balance(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tableau effectifs / proportions par classe pour chaque split."""
    rows = []
    for name, df in dfs.items():
        counts = df[config.LABEL_COL].value_counts().sort_index()
        total = int(counts.sum())
        for label, n in counts.items():
            rows.append(
                {
                    "split": name,
                    "label": config.LABEL_NAMES[label] if label >= 0 else "sans label (-1)",
                    "n": int(n),
                    "proportion": n / total,
                }
            )
    return pd.DataFrame(rows)


def word_count(texts: pd.Series) -> pd.Series:
    """Nombre de mots (tokens séparés par des espaces, SST-2 est déjà tokenisé)."""
    return texts.str.split().str.len()


if __name__ == "__main__":
    tr, ho, va = make_splits()
    print(f"train={len(tr)}  heldout={len(ho)}  validation={len(va)}")
    print(class_balance({"train": tr, "heldout": ho, "validation": va}).to_string(index=False))
