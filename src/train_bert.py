"""Fine-tuning de BERT (bert-base-uncased) sur SST-2 avec le Trainer de Hugging Face.

Usage (depuis la racine du projet, environnement activé) :

    python -m src.train_bert                 # entraînement + évaluation
    python -m src.train_bert --no-train      # recharge outputs/models/bert_best et évalue seulement
    python -m src.train_bert --model-name distilbert-base-uncased

Protocole :
- entraînement sur 95 % du train ; sélection du meilleur epoch sur le held-out (5 %) ;
- évaluation finale sur la validation (872 phrases), identique à la baseline.

Compatible transformers 4.4x et 5.x (`warmup_ratio` -> `warmup_steps` flottant,
`evaluation_strategy` -> `eval_strategy`, `tokenizer` -> `processing_class`).
"""
from __future__ import annotations

import argparse
import inspect
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from transformers import set_seed as hf_set_seed

try:
    from . import analysis, config, data
except ImportError:  # pragma: no cover
    import analysis  # type: ignore
    import config  # type: ignore
    import data  # type: ignore


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------


def to_hf_dataset(df: pd.DataFrame, tokenizer, max_length: int = config.MAX_LENGTH) -> Dataset:
    """DataFrame -> Dataset Hugging Face tokenisé (sans padding : fait par le data collator)."""
    ds = Dataset.from_pandas(df[[config.TEXT_COL, config.LABEL_COL]], preserve_index=False)
    return ds.map(
        lambda batch: tokenizer(batch[config.TEXT_COL], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=[config.TEXT_COL],
    )


# --------------------------------------------------------------------------
# Métriques pour le Trainer
# --------------------------------------------------------------------------


def compute_metrics(eval_pred) -> dict:
    """Accuracy et F1 macro à partir des logits (utilisé à chaque epoch sur le held-out)."""
    logits, labels = eval_pred.predictions, eval_pred.label_ids
    if isinstance(logits, tuple):
        logits = logits[0]
    preds = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, preds), "f1_macro": f1_score(labels, preds, average="macro")}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------
# Compatibilité entre versions de transformers
# --------------------------------------------------------------------------


def make_training_args(output_dir, use_fp16: bool, **overrides) -> TrainingArguments:
    """Construit les TrainingArguments du projet en s'adaptant à la version installée."""
    params = inspect.signature(TrainingArguments.__init__).parameters
    kwargs = dict(
        output_dir=str(output_dir),
        learning_rate=config.LEARNING_RATE,
        per_device_train_batch_size=config.BATCH_SIZE,
        per_device_eval_batch_size=config.EVAL_BATCH_SIZE,
        num_train_epochs=config.NUM_EPOCHS,
        weight_decay=config.WEIGHT_DECAY,
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",     # accuracy du held-out
        greater_is_better=True,
        save_total_limit=2,                   # garde le meilleur + le dernier checkpoint
        save_only_model=True,                 # poids seuls (~440 Mo) : pas de reprise, mais disque économisé
        logging_strategy="steps",
        logging_steps=config.LOGGING_STEPS,
        fp16=use_fp16,
        report_to="none",
        seed=config.SEED,
        data_seed=config.SEED,
        dataloader_num_workers=0,             # 0 = le plus sûr sous Windows
    )
    # warmup : transformers 4.x -> warmup_ratio ; 5.x -> warmup_steps flottant dans [0, 1) = ratio
    if "warmup_ratio" in params:
        kwargs["warmup_ratio"] = config.WARMUP_RATIO
    else:
        kwargs["warmup_steps"] = config.WARMUP_RATIO
    # évaluation à chaque epoch : eval_strategy (récent) ou evaluation_strategy (ancien)
    kwargs["eval_strategy" if "eval_strategy" in params else "evaluation_strategy"] = "epoch"
    kwargs.update(overrides)
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in params})


def make_trainer(model, args, train_ds, eval_ds, tokenizer) -> Trainer:
    """Construit le Trainer (processing_class en 5.x, tokenizer en 4.x)."""
    tok_key = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
    return Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        **{tok_key: tokenizer},
    )


# --------------------------------------------------------------------------
# Inférence
# --------------------------------------------------------------------------


@torch.inference_mode()
def predict_proba(model, tokenizer, texts: list[str], device: str, batch_size: int = config.EVAL_BATCH_SIZE,
                  max_length: int = config.MAX_LENGTH) -> np.ndarray:
    """Probabilités (n, 2) pour une liste de phrases, par lots, avec autocast fp16 sur GPU."""
    model.eval()
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(**enc).logits
        out.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tuning BERT sur SST-2")
    p.add_argument("--model-name", default=config.MODEL_NAME)
    p.add_argument("--epochs", type=float, default=config.NUM_EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--no-train", action="store_true", help="recharger le meilleur modèle sauvegardé au lieu d'entraîner")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config.set_seed()
    hf_set_seed(config.SEED)
    config.ensure_dirs()
    device = config.get_device()
    use_fp16 = device == "cuda"
    print(f"Appareil : {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    train_df, heldout_df, val_df = data.make_splits()
    print(f"train={len(train_df)}  heldout={len(heldout_df)}  validation={len(val_df)}")

    model_src = str(config.BERT_BEST_DIR) if args.no_train else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(model_src)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_src,
        num_labels=2,
        id2label=dict(enumerate(config.LABEL_NAMES)),
        label2id={n: i for i, n in enumerate(config.LABEL_NAMES)},
    )

    train_ds = to_hf_dataset(train_df, tokenizer)
    heldout_ds = to_hf_dataset(heldout_df, tokenizer)
    val_ds = to_hf_dataset(val_df, tokenizer)

    training_args = make_training_args(
        config.BERT_CHECKPOINTS_DIR, use_fp16,
        num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
    )
    trainer = make_trainer(model, training_args, train_ds, heldout_ds, tokenizer)

    metrics: dict = {"model": args.model_name if not args.no_train else model_src}
    if not args.no_train:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        train_output = trainer.train()
        metrics["train_time_s"] = time.perf_counter() - t0
        metrics["train_runtime_trainer_s"] = train_output.metrics.get("train_runtime")
        metrics["best_checkpoint"] = trainer.state.best_model_checkpoint
        metrics["best_heldout_accuracy"] = trainer.state.best_metric
        if device == "cuda":
            metrics["gpu_peak_memory_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        trainer.save_model(str(config.BERT_BEST_DIR))
        tokenizer.save_pretrained(str(config.BERT_BEST_DIR))
        analysis.save_json(
            {"log_history": trainer.state.log_history, "train_time_s": metrics["train_time_s"],
             "best_checkpoint": metrics["best_checkpoint"], "best_heldout_accuracy": metrics["best_heldout_accuracy"]},
            config.BERT_LOG_HISTORY_FILE,
        )
        print(f"Entraînement : {metrics['train_time_s'] / 60:.1f} min | meilleur checkpoint : {metrics['best_checkpoint']}")
    elif config.BERT_LOG_HISTORY_FILE.exists():
        # conserver le temps d'entraînement mesuré lors du run précédent (notebook ou script)
        old = analysis.load_json(config.BERT_LOG_HISTORY_FILE)
        metrics.update({k: old[k] for k in ("train_time_s", "best_heldout_accuracy", "best_checkpoint") if k in old})

    # ---- Évaluation finale sur la validation -------------------------------
    pred_out = trainer.predict(val_ds)
    logits = pred_out.predictions[0] if isinstance(pred_out.predictions, tuple) else pred_out.predictions
    probs = softmax(logits)
    pred = probs.argmax(axis=1)
    y_val = val_df[config.LABEL_COL].values
    print(f"\nAccuracy validation : {accuracy_score(y_val, pred):.4f}")
    print(classification_report(y_val, pred, target_names=config.LABEL_NAMES, digits=4))

    model.to(device)
    latency = analysis.measure_latency(
        lambda t: predict_proba(model, tokenizer, t, device),
        val_df[config.TEXT_COL].tolist(), batch_size=config.EVAL_BATCH_SIZE, sync_cuda=(device == "cuda"),
    )

    pd.DataFrame(
        {"idx": val_df["idx"].values, "sentence": val_df[config.TEXT_COL].values,
         "label": y_val, "pred": pred, "prob_pos": probs[:, 1]}
    ).to_csv(config.BERT_PRED_FILE, index=False)

    metrics.update(
        **analysis.classification_metrics(y_val, pred),
        n_params=int(model.num_parameters()),
        latency_ms_batch=latency["ms_per_sentence_batch"],
        latency_ms_single=latency["ms_single_median"],
        device=device,
        fp16=use_fp16,
        hyperparameters=dict(lr=config.LEARNING_RATE, batch_size=args.batch_size, epochs=args.epochs,
                             max_length=config.MAX_LENGTH, warmup_ratio=config.WARMUP_RATIO,
                             weight_decay=config.WEIGHT_DECAY),
    )
    analysis.save_json(metrics, config.BERT_METRICS_FILE)
    print(f"Prédictions -> {config.BERT_PRED_FILE}\nMétriques   -> {config.BERT_METRICS_FILE}")


if __name__ == "__main__":
    main()
