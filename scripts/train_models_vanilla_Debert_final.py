"""Model training for document classification and market impact prediction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import os
# 解决 Windows/Intel 库冲突和分词器死锁问题
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.utils.class_weight import compute_class_weight

from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)

try:
    from transformers import DebertaV2Tokenizer
except ImportError:
    DebertaV2Tokenizer = None

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "processed" / "document_level.parquet"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# --- 1. WeightedTrainer ---
class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        if class_weights is not None:
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            self.class_weights = None

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if self.class_weights is not None:
            loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(model.device))
        else:
            loss_fct = nn.CrossEntropyLoss()

        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def load_dataset() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values("release_date").reset_index(drop=True)
    return df


def chronological_stratified_split(
    df: pd.DataFrame, label_col: str, test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_indices: List[int] = []
    test_indices: List[int] = []
    for _, group in df.groupby(label_col):
        group = group.sort_values("release_date")
        if len(group) < 2:
            train_indices.extend(group.index)
            continue
        cutoff = int(len(group) * (1 - test_size))
        cutoff = min(max(cutoff, 1), len(group) - 1)
        train_indices.extend(group.index[:cutoff])
        test_indices.extend(group.index[cutoff:])

    train = df.loc[train_indices].sort_values("release_date")
    test = df.loc[test_indices].sort_values("release_date")
    return train, test


def bucket_labels(df: pd.DataFrame, min_support: int = 50) -> pd.DataFrame:
    df = df.copy()
    label_map = {
        "policy_statements": "fomc_statement",
        "fomc_statement": "fomc_statement",
        "minutes": "meeting_minutes",
        "meeting_minutes": "meeting_minutes"
    }
    df["document_kind"] = df["document_kind"].replace(label_map)
    counts = df["document_kind"].value_counts()
    major = counts[counts >= min_support].index
    df["document_bucket"] = df["document_kind"].where(
        df["document_kind"].isin(major), "other"
    )
    return df


def prepare_text_subset(df: pd.DataFrame) -> pd.DataFrame:
    subset = df.dropna(subset=["text", "document_kind"]).copy()
    subset = bucket_labels(subset, min_support=20)
    subset = subset[subset["document_bucket"].notna()]
    return subset


# --- TF-IDF Baseline ---
def train_text_classifier_tfidf(subset: pd.DataFrame) -> None:
    print("\nTraining Baseline TF-IDF Model...")
    train, test = chronological_stratified_split(subset, "document_bucket")
    pipeline = Pipeline(
        steps=[
            ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced", verbose=0)),
        ]
    )
    pipeline.fit(train["text"], train["document_bucket"])
    preds = pipeline.predict(test["text"])
    acc = accuracy_score(test["document_bucket"], preds)
    f1 = f1_score(test["document_bucket"], preds, average="macro")
    print("Text Classification Metrics (TF-IDF)")
    print(f"Accuracy: {acc:.3f}")
    print(f"Macro F1: {f1:.3f}")
    print(classification_report(test["document_bucket"], preds, digits=3, zero_division=0))
    joblib.dump(pipeline, MODEL_DIR / "text_classifier_tfidf.joblib")


# --- Market Model ---
def train_market_model(df: pd.DataFrame) -> None:
    print("\nTraining Market Impact Model (Optimized)...")
    target = "vol_spike"
    subset = df.dropna(subset=[target, "text", "vix_close"])
    subset = subset.copy()

    numeric_features = [
        "char_len", "word_count", "avg_word_len",
        "vix_close", "vix_prev_close", "vix_5d_mean",
        "vix_5d_std", "vix_21d_std", "vix_trend_5d",
        "vix_return_1d",
        "meeting_year", "meeting_month", "release_year", "release_month",
    ]
    numeric_features = [col for col in numeric_features if col in subset.columns]

    train, test = chronological_stratified_split(subset, target)

    preprocessor = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(max_features=20000, ngram_range=(1, 1), min_df=5), "text"),
            ("num", Pipeline(steps=[("impute", SimpleImputer(strategy="median")), ("scale", MaxAbsScaler())]), numeric_features),
        ]
    )

    model = LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear")
    pipeline = Pipeline(steps=[("features", preprocessor), ("clf", model)])

    pipeline.fit(train, train[target])

    proba = pipeline.predict_proba(test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(test[target], proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    preds = (proba >= best_threshold).astype(int)
    auc = roc_auc_score(test[target], proba)

    print("Market Impact Model Metrics (Tuned)")
    print(f"ROC AUC: {auc:.3f}")
    print(classification_report(test[target], preds, digits=3))

    joblib.dump(pipeline, MODEL_DIR / "Debert_market_impact_model.joblib")
    with open(MODEL_DIR / "Debert_market_threshold.json", "w") as f:
        json.dump({"threshold": float(best_threshold)}, f)


# --- Helpers ---
def tokenize_function(examples, tokenizer, max_length):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )

def compute_lora_metrics(predictions):
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

def _load_tokenizer(model_name: str):
    last_error: Exception | None = None
    for use_fast in (True, False):
        try:
            return AutoTokenizer.from_pretrained(model_name, use_fast=use_fast)
        except Exception as err:
            last_error = err

    if "deberta" in model_name.lower() and DebertaV2Tokenizer is not None:
        try:
            return DebertaV2Tokenizer.from_pretrained(model_name)
        except Exception:
            pass
    raise RuntimeError(f"Unable to load tokenizer for {model_name}. Last error: {last_error}")


# --- 3. LoRA Training ---
def train_text_classifier_lora(subset: pd.DataFrame, model_name: str = "microsoft/deberta-v3-base") -> None:
    print(f"\nTraining LoRA Model: {model_name}")
    subset = subset.copy()
    label_list = sorted(subset["document_bucket"].unique())
    label2id = {label: idx for idx, label in enumerate(label_list)}
    subset["label"] = subset["document_bucket"].map(label2id)

    train_df, eval_df = chronological_stratified_split(subset, "document_bucket")

    class_weights = compute_class_weight("balanced", classes=np.unique(train_df["label"]), y=train_df["label"])

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    eval_ds = Dataset.from_pandas(eval_df[["text", "label"]], preserve_index=False)

    tokenizer = _load_tokenizer(model_name)
    MAX_LENGTH = 1024

    train_ds = train_ds.map(lambda batch: tokenize_function(batch, tokenizer, MAX_LENGTH), batched=True)
    eval_ds = eval_ds.map(lambda batch: tokenize_function(batch, tokenizer, MAX_LENGTH), batched=True)

    columns = ["input_ids", "attention_mask", "label"]
    train_ds.set_format(type="torch", columns=columns)
    eval_ds.set_format(type="torch", columns=columns)

    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_list),
        id2label={i: l for l, i in label2id.items()},
        label2id=label2id,
    )

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.1, bias="none",
        task_type=TaskType.SEQ_CLS,
        target_modules=["query_proj", "key_proj", "value_proj", "dense"],
        modules_to_save=["classifier", "pooler"]
    )

    model = get_peft_model(base_model, lora_config)
    output_dir = MODEL_DIR / "text_classifier_lora"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-4,
        num_train_epochs=20,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,
        warmup_ratio=0.1, weight_decay=0.05,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="accuracy",
        logging_steps=20, save_total_limit=2
    )

    trainer = WeightedTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=eval_ds,
        tokenizer=tokenizer, compute_metrics=compute_lora_metrics,
        class_weights=class_weights, callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    with open(output_dir / "label_mapping.json", "w") as f:
        json.dump(label2id, f)


# --- 4. Full Fine-tuning ---
def train_text_classifier_full(subset: pd.DataFrame, model_name: str = "microsoft/deberta-v3-base") -> None:
    print(f"\nTraining Full Fine-Tuning Model: {model_name}")
    print("⚠️  Warning: This will use significantly more VRAM than LoRA. Adjust batch_size if OOM occurs.")

    # 1. Data Prep
    subset = subset.copy()
    label_list = sorted(subset["document_bucket"].unique())
    label2id = {label: idx for idx, label in enumerate(label_list)}
    subset["label"] = subset["document_bucket"].map(label2id)

    train_df, eval_df = chronological_stratified_split(subset, "document_bucket")

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_df["label"]),
        y=train_df["label"]
    )
    print(f"Class Weights: {dict(zip(label_list, np.round(class_weights, 2)))}")

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    eval_ds = Dataset.from_pandas(eval_df[["text", "label"]], preserve_index=False)

    tokenizer = _load_tokenizer(model_name)
    MAX_LENGTH = 1024
    print(f"Using Max Length: {MAX_LENGTH}")

    train_ds = train_ds.map(lambda batch: tokenize_function(batch, tokenizer, MAX_LENGTH), batched=True)
    eval_ds = eval_ds.map(lambda batch: tokenize_function(batch, tokenizer, MAX_LENGTH), batched=True)

    columns = ["input_ids", "attention_mask", "label"]
    train_ds.set_format(type="torch", columns=columns)
    eval_ds.set_format(type="torch", columns=columns)

    # 2. Model Loading
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_list),
        id2label={i: l for l, i in label2id.items()},
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    # 显存优化
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    output_dir = MODEL_DIR / "text_classifier_full_finetune"

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=2e-5,
        num_train_epochs=15,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=8,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        save_total_limit=2,
        dataloader_num_workers=0,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_lora_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    trainer.train()

    print("\nFinal Evaluation on Test Set (Full Finetune):")
    preds = trainer.predict(eval_ds)
    y_true = eval_df["label"].to_numpy()
    y_pred = np.argmax(preds.predictions, axis=-1)
    true_labels = [label_list[idx] for idx in y_true]
    pred_labels = [label_list[idx] for idx in y_pred]

    print(classification_report(true_labels, pred_labels, digits=3, zero_division=0))

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    with open(output_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2)
    print(f"Full Finetune Model saved to {output_dir}")


# --- 5. NEW: Vanilla (Linear Probe) Benchmark ---
def train_text_classifier_vanilla(subset: pd.DataFrame, model_name: str = "microsoft/deberta-v3-base") -> None:
    print(f"\nTraining Vanilla Benchmark (Linear Probe): {model_name}")
    print("ℹ️  Info: Freezing all Transformer layers. Only training the Classifier Head.")

    # 1. Data Prep (Identical to others for fair comparison)
    subset = subset.copy()
    label_list = sorted(subset["document_bucket"].unique())
    label2id = {label: idx for idx, label in enumerate(label_list)}
    subset["label"] = subset["document_bucket"].map(label2id)

    train_df, eval_df = chronological_stratified_split(subset, "document_bucket")

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(train_df["label"]),
        y=train_df["label"]
    )
    print(f"Class Weights: {dict(zip(label_list, np.round(class_weights, 2)))}")

    train_ds = Dataset.from_pandas(train_df[["text", "label"]], preserve_index=False)
    eval_ds = Dataset.from_pandas(eval_df[["text", "label"]], preserve_index=False)

    tokenizer = _load_tokenizer(model_name)
    MAX_LENGTH = 1024

    train_ds = train_ds.map(lambda batch: tokenize_function(batch, tokenizer, MAX_LENGTH), batched=True)
    eval_ds = eval_ds.map(lambda batch: tokenize_function(batch, tokenizer, MAX_LENGTH), batched=True)

    columns = ["input_ids", "attention_mask", "label"]
    train_ds.set_format(type="torch", columns=columns)
    eval_ds.set_format(type="torch", columns=columns)

    # 2. Model Loading
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(label_list),
        id2label={i: l for l, i in label2id.items()},
        label2id=label2id,
        ignore_mismatched_sizes=True
    )

    # =========================================================================
    # [核心修改] 冻结除分类头以外的所有参数 (Linear Probe)
    # =========================================================================
    print("🥶 Freezing Backbone...")
    trainable_params = 0
    all_params = 0

    for name, param in model.named_parameters():
        all_params += param.numel()
        # 仅让包含 'classifier' 或 'pooler' 的层参与训练
        # DeBERTa V3 的结构通常是 deberta.encoder... 然后是 classifier
        if "classifier" in name or "pooler" in name:
            param.requires_grad = True
            trainable_params += param.numel()
        else:
            param.requires_grad = False

    print(f"   Trainable params: {trainable_params} / {all_params} ({trainable_params/all_params:.2%})")
    # =========================================================================

    output_dir = MODEL_DIR / "text_classifier_vanilla"

    # 3. Training Arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=1e-3,  # Linear Probe 通常可以用大一点的学习率
        num_train_epochs=10, # 收敛很快
        per_device_train_batch_size=8,  # 冻结后显存占用极小，可以增大 Batch
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=1,
        warmup_ratio=0.1,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        save_total_limit=1,
        dataloader_num_workers=0,
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_lora_metrics,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    # 这里的 train 其实只是训练分类头，速度非常快
    trainer.train()

    print("\nFinal Evaluation on Test Set (Vanilla Baseline):")
    preds = trainer.predict(eval_ds)
    y_true = eval_df["label"].to_numpy()
    y_pred = np.argmax(preds.predictions, axis=-1)
    true_labels = [label_list[idx] for idx in y_true]
    pred_labels = [label_list[idx] for idx in y_pred]

    print(classification_report(true_labels, pred_labels, digits=3, zero_division=0))

    # 保存模型 (虽然是 Vanilla，但头是训练过的，需要保存)
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    with open(output_dir / "label_mapping.json", "w", encoding="utf-8") as f:
        json.dump(label2id, f, indent=2)
    print(f"Vanilla Baseline Model saved to {output_dir}")


def train_text_classifier(df: pd.DataFrame, strategy: str = "tfidf", model_name: str = "microsoft/deberta-v3-base") -> None:
    subset = prepare_text_subset(df)
    print(f"Training on {len(subset)} documents. Labels: {subset['document_bucket'].unique()}")

    if strategy == "lora":
        train_text_classifier_lora(subset, model_name=model_name)
    elif strategy == "full":
        train_text_classifier_full(subset, model_name=model_name)
    elif strategy == "vanilla":
        train_text_classifier_vanilla(subset, model_name=model_name)
    else:
        train_text_classifier_tfidf(subset)


def main(task: str, text_strategy: str, lora_model: str) -> None:
    df = load_dataset()
    if task in {"text", "all"}:
        train_text_classifier(df, strategy=text_strategy, model_name=lora_model)
    if task in {"market", "all"}:
        train_market_model(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["text", "market", "all"], default="all")
    # [核心修改] 增加 vanilla 选项
    parser.add_argument("--text-strategy", choices=["tfidf", "lora", "full", "vanilla"], default="vanilla")
    parser.add_argument("--lora-model", default="microsoft/deberta-v3-base")
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: Using CPU. Training will be slow.")

    main(task=args.task, text_strategy=args.text_strategy, lora_model=args.lora_model)