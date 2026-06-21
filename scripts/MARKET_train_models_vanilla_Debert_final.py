"""
Market Impact Training Script (Using Vanilla Pre-trained DeBERTa).
功能：
1. 加载官方原始 DeBERTa 模型 (microsoft/deberta-v3-base)。
2. 不进行任何微调，直接提取文本的深度语义特征 (Embeddings)。
3. 结合市场数值特征，训练 VIX 波动预测模型。
目标：作为 Baseline，评估预训练模型原本的语义理解能力在金融预测上的表现。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import sys

# --- 1. 环境设置 ---
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Hugging Face
from transformers import AutoTokenizer, AutoModel

# 路径设置
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "processed" / "document_level.parquet"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# 【核心修改】指定官方模型名称，而非本地路径
VANILLA_MODEL_NAME = "microsoft/deberta-v3-base"

def load_dataset() -> pd.DataFrame:
    print(f"📂 加载数据: {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values("release_date").reset_index(drop=True)
    return df


def _load_tokenizer(model_name: str):
    """加载分词器"""
    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def get_vanilla_embeddings(text_list: list[str], model_name: str, batch_size: int = 16) -> np.ndarray:
    """
    核心函数：加载原始预训练模型并提取特征。
    """
    print(f"\n🚀 正在加载原始预训练模型: {model_name}")
    print("ℹ️  注意：此模型直接来自 HuggingFace，未在你的数据上微调。")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Using device: {device}")

    # 1. 加载分词器和模型
    tokenizer = _load_tokenizer(model_name)
    base_model = AutoModel.from_pretrained(model_name)

    base_model.to(device)
    base_model.eval() # 设为评估模式，冻结 Dropout 等层

    embeddings = []
    total = len(text_list)
    print(f"   开始提取 {total} 篇文档的语义特征...")

    # 2. 批量推理
    with torch.no_grad():
        for i in range(0, total, batch_size):
            batch_texts = text_list[i : i + batch_size]

            # Tokenize
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            ).to(device)

            # Forward pass
            outputs = base_model(**inputs)

            # 提取 [CLS] token (position 0)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_embeddings)

            # 进度条
            if (i // batch_size) % 10 == 0 and i > 0:
                print(f"   已处理: {min(i + batch_size, total)}/{total}")

    all_embeddings = np.vstack(embeddings)
    print(f"✅ 特征提取完成。特征矩阵形状: {all_embeddings.shape}")
    return all_embeddings


def train_market_model_vanilla(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("🔥 训练市场影响预测模型 (基于 Vanilla DeBERTa Baseline)")
    print("="*60)

    target = "vol_spike"

    # 1. 数据清洗
    subset = df.dropna(subset=[target, "text", "vix_close"]).copy()
    print(f"有效样本数: {len(subset)}")

    # 2. 准备特征缓存 (使用 vanilla 专用的缓存文件名)
    cache_file = MODEL_DIR / "vanilla_embeddings_cache.npy"

    # 检查缓存
    if cache_file.exists():
        cached_data = np.load(cache_file)
        if len(cached_data) == len(subset):
            print("⚡ 发现有效的原始模型特征缓存，直接加载...")
            text_features = cached_data
        else:
            print("⚠️ 缓存数据量不匹配，重新计算...")
            text_features = get_vanilla_embeddings(subset["text"].tolist(), VANILLA_MODEL_NAME)
            np.save(cache_file, text_features)
    else:
        print("Settings: 无缓存，开始计算特征...")
        text_features = get_vanilla_embeddings(subset["text"].tolist(), VANILLA_MODEL_NAME)
        np.save(cache_file, text_features)

    # 3. 准备数值特征
    numeric_cols = [
        "char_len", "word_count", "vix_close", "vix_prev_close",
        "vix_5d_mean", "vix_trend_5d", "vix_return_1d"
    ]
    valid_num_cols = [c for c in numeric_cols if c in subset.columns]
    print(f"使用的数值特征: {valid_num_cols}")

    num_data = subset[valid_num_cols].fillna(0).values

    # 标准化
    scaler = StandardScaler()
    num_data_scaled = scaler.fit_transform(num_data)

    # 4. 特征融合
    print("🔗 拼接特征向量...")
    X = np.hstack([text_features, num_data_scaled])
    y = subset[target].values

    # 5. 划分 (Random State 42 保证与 Full Finetune 版本的数据划分一致，具有可比性)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. 训练
    print("🏋️ 开始训练分类器 (Logistic Regression)...")
    clf = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="lbfgs",
        C=1.0
    )
    clf.fit(X_train, y_train)

    # 7. 评估
    print("\n📊 评估结果 (Vanilla Baseline):")
    proba = clf.predict_proba(X_test)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_test, proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]

    preds = (proba >= best_threshold).astype(int)
    auc_score = roc_auc_score(y_test, proba)

    print(f"✅ 最佳判定阈值: {best_threshold:.4f}")
    print(f"✅ ROC AUC Score: {auc_score:.4f}")
    print("\n分类报告:")
    print(classification_report(y_test, preds, digits=3))

    # 8. 保存
    # 保存文件名改为 Vanilla_...
    model_packet = {
        "classifier": clf,
        "scaler": scaler,
        "numeric_cols": valid_num_cols,
        "threshold": float(best_threshold),
        "base_model": VANILLA_MODEL_NAME # 记录一下
    }

    save_path = MODEL_DIR / "Vanilla_debert_market_impact_model.joblib"
    joblib.dump(model_packet, save_path)
    print(f"\n🎉 Baseline 模型已保存至: {save_path}")

    # 单独保存阈值
    with open(MODEL_DIR / "Vanilla_debert_market_threshold.json", "w") as f:
        json.dump({"threshold": float(best_threshold)}, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force-extract", action="store_true", help="强制重新提取特征，忽略缓存")
    args = parser.parse_args()

    if args.force_extract:
        cache_p = MODEL_DIR / "vanilla_embeddings_cache.npy"
        if cache_p.exists():
            os.remove(cache_p)
            print("已清除特征缓存。")

    df_all = load_dataset()
    train_market_model_vanilla(df_all)