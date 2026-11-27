"""Baseline TF-IDF + régression logistique sur SST-2.

Usage (depuis la racine du projet, environnement activé) :

    python -m src.baseline

Étapes :
1. GridSearchCV (cv=3) sur ngram_range et C, sur le train (95 %) ;
2. accuracy sur le held-out (5 %) pour information ;
3. évaluation finale sur la validation (872 phrases) ;
4. sauvegarde des prédictions (CSV), des métriques (JSON) et des mots les plus influents.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

try:
    from . import analysis, config, data
except ImportError:  # pragma: no cover
    import analysis  # type: ignore
    import config  # type: ignore
    import data  # type: ignore


def build_pipeline() -> Pipeline:
    """TF-IDF (sublinear_tf, min_df=2) + régression logistique."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(sublinear_tf=True, min_df=2)),
            ("clf", LogisticRegression(max_iter=2000, random_state=config.SEED)),
        ]
    )


def grid_search(train_df: pd.DataFrame, n_jobs: int = -1, verbose: int = 1) -> tuple[GridSearchCV, dict]:
    """Lance la recherche d'hyperparamètres et mesure les temps.

    Retourne (grid, temps) avec :
    - grid_search_time_s : durée totale de la recherche (10 combinaisons x 3 folds + refit) ;
    - train_time_s       : durée du ré-entraînement final du meilleur modèle (refit_time_),
                           c'est le chiffre comparable au temps d'entraînement de BERT.
    """
    grid = GridSearchCV(
        build_pipeline(),
        param_grid=config.BASELINE_PARAM_GRID,
        cv=config.BASELINE_CV,
        scoring="accuracy",
        n_jobs=n_jobs,
        refit=True,
        verbose=verbose,
    )
    t0 = time.perf_counter()
    grid.fit(train_df[config.TEXT_COL], train_df[config.LABEL_COL])
    total = time.perf_counter() - t0
    return grid, {"grid_search_time_s": total, "train_time_s": float(grid.refit_time_)}


def top_features(pipeline: Pipeline, n: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mots / n-grammes aux coefficients les plus positifs et les plus négatifs."""
    vocab = pipeline.named_steps["tfidf"].get_feature_names_out()
    coefs = pipeline.named_steps["clf"].coef_.ravel()
    order = np.argsort(coefs)
    pos = pd.DataFrame({"terme": vocab[order[::-1][:n]], "coef": coefs[order[::-1][:n]]})
    neg = pd.DataFrame({"terme": vocab[order[:n]], "coef": coefs[order[:n]]})
    return pos, neg


def n_parameters(pipeline: Pipeline) -> int:
    """Nombre de paramètres appris par la régression logistique (poids + biais)."""
    clf = pipeline.named_steps["clf"]
    return int(clf.coef_.size + clf.intercept_.size)


def predictions_frame(val_df: pd.DataFrame, pred: np.ndarray, prob_pos: np.ndarray) -> pd.DataFrame:
    """Format commun des fichiers de prédictions (identique pour BERT)."""
    return pd.DataFrame(
        {
            "idx": val_df["idx"].values,
            "sentence": val_df[config.TEXT_COL].values,
            "label": val_df[config.LABEL_COL].values,
            "pred": pred,
            "prob_pos": prob_pos,
        }
    )


def main() -> None:
    config.set_seed()
    config.ensure_dirs()
    train_df, heldout_df, val_df = data.make_splits()
    print(f"train={len(train_df)}  heldout={len(heldout_df)}  validation={len(val_df)}")

    grid, times = grid_search(train_df)
    best = grid.best_estimator_
    print(f"Meilleurs paramètres : {grid.best_params_}  (CV accuracy = {grid.best_score_:.4f})")
    print(f"Recherche : {times['grid_search_time_s']:.1f} s | refit final : {times['train_time_s']:.1f} s")

    heldout_acc = accuracy_score(heldout_df[config.LABEL_COL], best.predict(heldout_df[config.TEXT_COL]))
    print(f"Accuracy held-out : {heldout_acc:.4f}")

    X_val, y_val = val_df[config.TEXT_COL], val_df[config.LABEL_COL]
    prob_pos = best.predict_proba(X_val)[:, 1]
    pred = (prob_pos >= 0.5).astype(int)
    print(f"\nAccuracy validation : {accuracy_score(y_val, pred):.4f}")
    print(classification_report(y_val, pred, target_names=config.LABEL_NAMES, digits=4))

    latency = analysis.measure_latency(lambda t: best.predict_proba(t), X_val.tolist(), batch_size=config.EVAL_BATCH_SIZE)

    predictions_frame(val_df, pred, prob_pos).to_csv(config.BASELINE_PRED_FILE, index=False)
    pos, neg = top_features(best, 20)
    pd.concat([pos.assign(sens="positif"), neg.assign(sens="négatif")]).to_csv(
        config.OUTPUTS_DIR / "baseline_top_features.csv", index=False
    )
    print("\nTop 20 termes positifs :", ", ".join(pos["terme"]))
    print("Top 20 termes négatifs :", ", ".join(neg["terme"]))

    metrics = {
        "model": "TF-IDF + LogisticRegression",
        "best_params": {k: list(v) if isinstance(v, tuple) else v for k, v in grid.best_params_.items()},
        "cv_accuracy": grid.best_score_,
        "heldout_accuracy": heldout_acc,
        **analysis.classification_metrics(y_val, pred),
        "n_params": n_parameters(best),
        "vocab_size": len(best.named_steps["tfidf"].vocabulary_),
        **times,
        "latency_ms_batch": latency["ms_per_sentence_batch"],
        "latency_ms_single": latency["ms_single_median"],
    }
    analysis.save_json(metrics, config.BASELINE_METRICS_FILE)
    print(f"\nPrédictions -> {config.BASELINE_PRED_FILE}\nMétriques   -> {config.BASELINE_METRICS_FILE}")


if __name__ == "__main__":
    main()
