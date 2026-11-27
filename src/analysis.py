"""Métriques, comparaison, test de McNemar, analyse des erreurs et figures.

Utilisable comme module (importé par le notebook) ou en ligne de commande :

    python -m src.analysis

Le mode ligne de commande lit les prédictions produites par `src.baseline` et
`src.train_bert` (outputs/predictions/*.csv) et génère tableaux + figures.
"""
from __future__ import annotations

import json
import re
import time
from typing import Callable, Sequence

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

try:
    from . import config
except ImportError:  # pragma: no cover
    import config  # type: ignore

# --------------------------------------------------------------------------
# Utilitaires généraux
# --------------------------------------------------------------------------


def save_fig(fig: plt.Figure, name: str, dpi: int = 150) -> str:
    """Sauvegarde une figure en PNG dans outputs/figures/ et retourne le chemin."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return str(path)


def save_json(obj: dict, path) -> None:
    """Écrit un dict en JSON (UTF-8, indenté)."""
    with open(path, "w", encoding="utf-8") as f:
        # default : convertit les scalaires numpy (np.int64, np.float32...) en types Python
        json.dump(obj, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def measure_latency(
    predict_fn: Callable[[list[str]], np.ndarray],
    texts: Sequence[str],
    batch_size: int,
    n_single: int = config.LATENCY_SINGLE_N,
    sync_cuda: bool = False,
) -> dict:
    """Mesure la latence d'inférence d'une fonction `predict_fn(list[str])`.

    Retourne :
    - ms_per_sentence_batch : temps total / nb phrases, en prédisant par lots de `batch_size` ;
    - ms_single_median      : latence médiane pour UNE phrase (lot de taille 1).
    Un appel d'échauffement est fait avant les mesures (initialisation CUDA, caches...).
    """
    texts = list(texts)

    def _sync():
        if sync_cuda:
            import torch

            torch.cuda.synchronize()

    predict_fn(texts[:batch_size])  # échauffement
    _sync()

    t0 = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        predict_fn(texts[i : i + batch_size])
    _sync()
    total = time.perf_counter() - t0

    singles = []
    for t in texts[:n_single]:
        t1 = time.perf_counter()
        predict_fn([t])
        _sync()
        singles.append(time.perf_counter() - t1)

    return {
        "ms_per_sentence_batch": 1000 * total / len(texts),
        "ms_single_median": 1000 * float(np.median(singles)),
        "batch_size": batch_size,
    }


# --------------------------------------------------------------------------
# Métriques et comparaison
# --------------------------------------------------------------------------


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy, F1 macro, précision / rappel / F1 par classe."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    for i, name in enumerate(config.LABEL_NAMES):
        out[f"precision_{name}"] = p[i]
        out[f"recall_{name}"] = r[i]
        out[f"f1_{name}"] = f[i]
    return out


def comparison_table(y_true, preds: dict[str, np.ndarray], extra: dict[str, dict] | None = None) -> pd.DataFrame:
    """Tableau comparatif : une ligne par modèle.

    `preds`  : {nom_modèle: prédictions}
    `extra`  : {nom_modèle: {"n_params": ..., "train_time_s": ..., "latency_ms_batch": ..., ...}}
    """
    rows = []
    for name, y_pred in preds.items():
        row = {"modèle": name, **classification_metrics(y_true, y_pred)}
        if extra and name in extra:
            row.update(extra[name])
        rows.append(row)
    return pd.DataFrame(rows).set_index("modèle")


def plot_confusion_matrices(y_true, preds: dict[str, np.ndarray], normalize: bool = False) -> plt.Figure:
    """Matrices de confusion côte à côte (une par modèle)."""
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (name, y_pred) in zip(axes, preds.items()):
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1], normalize="true" if normalize else None)
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2%" if normalize else "d",
            cmap="Blues",
            cbar=False,
            xticklabels=config.LABEL_NAMES,
            yticklabels=config.LABEL_NAMES,
            ax=ax,
        )
        ax.set_title(f"{name}\naccuracy = {accuracy_score(y_true, y_pred):.4f}")
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")
    fig.tight_layout()
    return fig


def mcnemar_test(y_true, pred_a, pred_b, name_a: str = "A", name_b: str = "B") -> dict:
    """Test de McNemar (statsmodels) entre deux classifieurs évalués sur les mêmes exemples.

    Table 2x2 : lignes = A correct / incorrect, colonnes = B correct / incorrect.
    Seules les cases discordantes (b = A juste & B faux, c = A faux & B juste) comptent.
    Test exact (binomial) si b + c < 25, sinon chi² avec correction de continuité.
    """
    from statsmodels.stats.contingency_tables import mcnemar

    y_true = np.asarray(y_true)
    a_ok = np.asarray(pred_a) == y_true
    b_ok = np.asarray(pred_b) == y_true
    table = np.array(
        [
            [np.sum(a_ok & b_ok), np.sum(a_ok & ~b_ok)],
            [np.sum(~a_ok & b_ok), np.sum(~a_ok & ~b_ok)],
        ]
    )
    b, c = int(table[0, 1]), int(table[1, 0])
    exact = (b + c) < 25
    res = mcnemar(table, exact=exact, correction=True)
    return {
        "table": pd.DataFrame(
            table,
            index=[f"{name_a} correct", f"{name_a} incorrect"],
            columns=[f"{name_b} correct", f"{name_b} incorrect"],
        ),
        f"{name_a}_correct_{name_b}_wrong": b,
        f"{name_a}_wrong_{name_b}_correct": c,
        "test": "exact (binomial)" if exact else "chi2 avec correction de continuité",
        "statistic": float(res.statistic),
        "pvalue": float(res.pvalue),
    }


# --------------------------------------------------------------------------
# Analyse des erreurs
# --------------------------------------------------------------------------

NEGATION_RE = re.compile(r"\b(not|never|no)\b|n't\b", flags=re.IGNORECASE)
CONTRAST_RE = re.compile(r"\bbut\b", flags=re.IGNORECASE)
LENGTH_BINS = [0, 10, 20, 30, np.inf]
LENGTH_LABELS = ["1-10", "11-20", "21-30", "31+"]


def build_error_frame(
    val_df: pd.DataFrame,
    baseline_pred,
    baseline_prob_pos,
    bert_pred,
    bert_prob_pos,
) -> pd.DataFrame:
    """Assemble un DataFrame d'analyse : phrase, label, prédictions/probas des deux modèles,
    indicateurs de justesse, négation, contraste, longueur.
    """
    df = val_df[["idx", config.TEXT_COL, config.LABEL_COL]].copy().reset_index(drop=True)
    df["baseline_pred"] = np.asarray(baseline_pred)
    df["baseline_prob_pos"] = np.asarray(baseline_prob_pos)
    df["bert_pred"] = np.asarray(bert_pred)
    df["bert_prob_pos"] = np.asarray(bert_prob_pos)
    df["baseline_ok"] = df["baseline_pred"] == df[config.LABEL_COL]
    df["bert_ok"] = df["bert_pred"] == df[config.LABEL_COL]
    # confiance = probabilité de la classe prédite
    df["bert_confidence"] = np.where(df["bert_pred"] == 1, df["bert_prob_pos"], 1 - df["bert_prob_pos"])
    df["baseline_confidence"] = np.where(
        df["baseline_pred"] == 1, df["baseline_prob_pos"], 1 - df["baseline_prob_pos"]
    )
    df["n_words"] = df[config.TEXT_COL].str.split().str.len()
    df["length_bin"] = pd.cut(df["n_words"], bins=LENGTH_BINS, labels=LENGTH_LABELS)
    df["has_negation"] = df[config.TEXT_COL].str.contains(NEGATION_RE)
    df["has_contrast"] = df[config.TEXT_COL].str.contains(CONTRAST_RE)
    df["case"] = np.select(
        [
            df["bert_ok"] & df["baseline_ok"],
            df["bert_ok"] & ~df["baseline_ok"],
            ~df["bert_ok"] & df["baseline_ok"],
        ],
        ["les deux justes", "BERT juste / baseline fausse", "baseline juste / BERT faux"],
        default="les deux faux",
    )
    return df


def error_crosstab(err_df: pd.DataFrame) -> pd.DataFrame:
    """Tableau croisé justesse BERT x justesse baseline (avec totaux)."""
    return pd.crosstab(
        err_df["bert_ok"].map({True: "BERT juste", False: "BERT faux"}),
        err_df["baseline_ok"].map({True: "baseline juste", False: "baseline fausse"}),
        margins=True,
        margins_name="total",
    )


def subset(err_df: pd.DataFrame, case: str) -> pd.DataFrame:
    """Sous-ensemble d'un cas : 'bert_only', 'baseline_only', 'both_wrong', 'both_right'."""
    mapping = {
        "bert_only": "BERT juste / baseline fausse",
        "baseline_only": "baseline juste / BERT faux",
        "both_wrong": "les deux faux",
        "both_right": "les deux justes",
    }
    return err_df[err_df["case"] == mapping[case]]


def accuracy_by_group(err_df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Accuracy des deux modèles par modalité de `group_col` (avec effectifs)."""
    g = err_df.groupby(group_col, observed=False)
    out = pd.DataFrame(
        {
            "n": g.size(),
            "acc_baseline": g["baseline_ok"].mean(),
            "acc_bert": g["bert_ok"].mean(),
        }
    )
    out["écart (BERT - baseline)"] = out["acc_bert"] - out["acc_baseline"]
    return out


def linguistic_phenomena_table(err_df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy sur les phrases avec / sans négation et avec / sans contraste ('but')."""
    rows = []
    for col, label in (("has_negation", "négation (not, n't, never, no)"), ("has_contrast", "contraste (but)")):
        for flag in (True, False):
            sub = err_df[err_df[col] == flag]
            rows.append(
                {
                    "phénomène": label,
                    "présent": flag,
                    "n": len(sub),
                    "acc_baseline": sub["baseline_ok"].mean() if len(sub) else np.nan,
                    "acc_bert": sub["bert_ok"].mean() if len(sub) else np.nan,
                }
            )
    out = pd.DataFrame(rows).set_index(["phénomène", "présent"])
    out["écart (BERT - baseline)"] = out["acc_bert"] - out["acc_baseline"]
    return out


def most_confident_errors(err_df: pd.DataFrame, model: str = "bert", n: int = 15) -> pd.DataFrame:
    """Erreurs les plus confiantes d'un modèle ('bert' ou 'baseline')."""
    errs = err_df[~err_df[f"{model}_ok"]].sort_values(f"{model}_confidence", ascending=False)
    cols = [config.TEXT_COL, config.LABEL_COL, f"{model}_pred", f"{model}_confidence", "baseline_pred", "bert_pred"]
    return errs[list(dict.fromkeys(cols))].head(n)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def plot_length_histogram(train_df: pd.DataFrame, val_df: pd.DataFrame) -> plt.Figure:
    """Histogramme (densité) du nombre de mots, train vs validation."""
    fig, ax = plt.subplots(figsize=(8, 4))
    tr_len = train_df[config.TEXT_COL].str.split().str.len()
    va_len = val_df[config.TEXT_COL].str.split().str.len()
    bins = np.arange(0, max(tr_len.max(), va_len.max()) + 2)
    ax.hist(tr_len, bins=bins, alpha=0.6, density=True, label=f"train (médiane {tr_len.median():.0f})")
    ax.hist(va_len, bins=bins, alpha=0.6, density=True, label=f"validation (médiane {va_len.median():.0f})")
    ax.set_xlabel("Nombre de mots par phrase")
    ax.set_ylabel("Densité")
    ax.set_title("Longueur des phrases : train vs validation")
    ax.legend()
    fig.tight_layout()
    return fig


def log_history_to_frames(log_history: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sépare le log_history du Trainer en (logs d'entraînement par step, logs d'évaluation par epoch)."""
    train_logs = pd.DataFrame([e for e in log_history if "loss" in e and "eval_loss" not in e])
    eval_logs = pd.DataFrame([e for e in log_history if "eval_loss" in e])
    return train_logs, eval_logs


def plot_training_curves(log_history: list[dict]) -> plt.Figure:
    """Courbes de loss (train par step, held-out par epoch) et d'accuracy held-out par epoch."""
    train_logs, eval_logs = log_history_to_frames(log_history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    if not train_logs.empty:
        ax.plot(train_logs["epoch"], train_logs["loss"], label="loss train (par step)", alpha=0.8)
    if not eval_logs.empty:
        ax.plot(eval_logs["epoch"], eval_logs["eval_loss"], "o-", label="loss held-out (par epoch)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy")
    ax.set_title("Loss")
    ax.legend()

    ax = axes[1]
    if not eval_logs.empty and "eval_accuracy" in eval_logs:
        ax.plot(eval_logs["epoch"], eval_logs["eval_accuracy"], "o-", color="tab:green", label="accuracy held-out")
        if "eval_f1_macro" in eval_logs:
            ax.plot(eval_logs["epoch"], eval_logs["eval_f1_macro"], "s--", color="tab:olive", label="F1 macro held-out")
        for x, y in zip(eval_logs["epoch"], eval_logs["eval_accuracy"]):
            ax.annotate(f"{y:.4f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Accuracy sur le held-out (5 % du train)")
    ax.legend()
    fig.tight_layout()
    return fig


def plot_group_accuracy(table: pd.DataFrame, title: str) -> plt.Figure:
    """Diagramme en barres accuracy baseline vs BERT par groupe."""
    t = table[["acc_baseline", "acc_bert"]].copy()
    t.index = [" / ".join(map(str, i)) if isinstance(i, tuple) else str(i) for i in t.index]
    if "n" in table:
        t.index = [f"{lab}\n(n={n})" for lab, n in zip(t.index, table["n"])]
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(t)), 4))
    t.rename(columns={"acc_baseline": "TF-IDF + LogReg", "acc_bert": "BERT"}).plot.bar(ax=ax, rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Ligne de commande
# --------------------------------------------------------------------------


def main() -> None:
    matplotlib.use("Agg")  # pas d'affichage en ligne de commande
    config.ensure_dirs()
    try:
        from . import data
    except ImportError:  # pragma: no cover
        import data  # type: ignore

    for f in (config.BASELINE_PRED_FILE, config.BERT_PRED_FILE):
        if not f.exists():
            raise FileNotFoundError(f"{f} manquant : lancer d'abord src.baseline et src.train_bert.")

    base = pd.read_csv(config.BASELINE_PRED_FILE)
    bert = pd.read_csv(config.BERT_PRED_FILE)
    assert (base["idx"].values == bert["idx"].values).all(), "Les prédictions ne sont pas alignées."
    y = base["label"].values
    preds = {"TF-IDF + LogReg": base["pred"].values, "BERT": bert["pred"].values}

    # Informations coût (paramètres, temps, latence) issues des fichiers JSON
    extra = {}
    for name, f in (("TF-IDF + LogReg", config.BASELINE_METRICS_FILE), ("BERT", config.BERT_METRICS_FILE)):
        if f.exists():
            m = load_json(f)
            extra[name] = {k: m.get(k) for k in ("n_params", "train_time_s", "latency_ms_batch", "latency_ms_single")}

    table = comparison_table(y, preds, extra)
    print("\n=== Comparaison sur la validation (872 phrases) ===")
    print(table.T.to_string())
    table.to_csv(config.OUTPUTS_DIR / "comparison_table.csv")

    save_fig(plot_confusion_matrices(y, preds), "confusion_matrices")
    save_fig(plot_confusion_matrices(y, preds, normalize=True), "confusion_matrices_normalized")

    mc = mcnemar_test(y, preds["BERT"], preds["TF-IDF + LogReg"], "BERT", "baseline")
    print("\n=== Test de McNemar ===")
    print(mc["table"].to_string())
    print(f"{mc['test']} : statistique = {mc['statistic']:.3f}, p-value = {mc['pvalue']:.3g}")
    save_json({k: v for k, v in mc.items() if k != "table"} | {"table": mc["table"].values.tolist()},
              config.OUTPUTS_DIR / "mcnemar.json")

    _, _, val_df = data.make_splits()
    err = build_error_frame(val_df, base["pred"], base["prob_pos"], bert["pred"], bert["prob_pos"])
    err.to_csv(config.PREDICTIONS_DIR / "error_analysis.csv", index=False)

    print("\n=== Tableau croisé des erreurs ===")
    print(error_crosstab(err).to_string())
    ling = linguistic_phenomena_table(err)
    print("\n=== Négation / contraste ===")
    print(ling.to_string())
    by_len = accuracy_by_group(err, "length_bin")
    print("\n=== Accuracy par longueur ===")
    print(by_len.to_string())
    save_fig(plot_group_accuracy(ling, "Accuracy selon négation / contraste"), "accuracy_negation_contrast")
    save_fig(plot_group_accuracy(by_len, "Accuracy par tranche de longueur (mots)"), "accuracy_by_length")

    print("\n=== Erreurs BERT les plus confiantes ===")
    print(most_confident_errors(err, "bert", 10).to_string())

    if config.BERT_LOG_HISTORY_FILE.exists():
        save_fig(plot_training_curves(load_json(config.BERT_LOG_HISTORY_FILE)["log_history"]), "bert_training_curves")
    print(f"\nFigures dans {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
