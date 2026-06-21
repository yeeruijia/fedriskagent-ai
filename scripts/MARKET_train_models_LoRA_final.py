"""
Market Impact Training Script (Using Pre-trained LoRA).
功能：
1. 加载已训练好的 LoRA 模型 (models/text_classifier_lora)。
2. 提取文本的深度语义特征 (Embeddings)。
3. 结合市场数值特征，训练 VIX 波动预测模型。
无需重新训练 LoRA！
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import sys

# --- 1. 环境设置 ---
# 解决 Windows 下 Intel MKL 库冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# 禁止分词器并行，防止死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Hugging Face & PEFT
from peft import PeftModel, PeftConfig
from transformers import AutoTokenizer, AutoModel

# 路径设置
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "processed" / "document_level.parquet"
MODEL_DIR = BASE_DIR / "models"
LORA_MODEL_PATH = MODEL_DIR / "text_classifier_lora"

# 检查模型是否存在
if not LORA_MODEL_PATH.exists():
    print(f"❌ 错误：在 {LORA_MODEL_PATH} 找不到已训练的 LoRA 模型。")
    print("请确认你之前已经运行过文本分类训练，或者路径是否正确。")
    sys.exit(1)


def load_dataset() -> pd.DataFrame:
    print(f"📂 加载数据: {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values("release_date").reset_index(drop=True)
    return df


def _load_tokenizer(model_name: str):
    """加载与模型匹配的分词器"""
    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        # 回退方案
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def get_lora_embeddings(text_list: list[str], model_path: Path, batch_size: int = 16) -> np.ndarray:
    """
    核心函数：加载已保存的 LoRA 模型并提取特征。
    """
    print(f"\n🚀 正在加载已训练的 LoRA 模型: {model_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Using device: {device}")

    # 1. 读取 LoRA 配置，找到底座模型 (如 microsoft/deberta-v3-base)
    config = PeftConfig.from_pretrained(str(model_path))
    base_model_name = config.base_model_name_or_path

    # 2. 加载分词器和底座模型
    # 注意：这里用 AutoModel 而不是 AutoModelForSequenceClassification
    # 因为我们只需要提取特征向量，不需要分类头 logits
    tokenizer = _load_tokenizer(base_model_name)
    base_model = AutoModel.from_pretrained(base_model_name)

    # 3. 加载你的 LoRA 权重
    model = PeftModel.from_pretrained(base_model, str(model_path))
    model.to(device)
    model.eval()

    embeddings = []
    total = len(text_list)
    print(f"   开始提取 {total} 篇文档的语义特征...")

    # 4. 批量推理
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
            outputs = model.base_model(**inputs)

            # 提取 [CLS] token (position 0) 的向量
            # Shape: [batch_size, hidden_size] (DeBERTa通常是768)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            embeddings.append(cls_embeddings)

            # 进度条
            if (i // batch_size) % 10 == 0 and i > 0:
                print(f"   已处理: {min(i + batch_size, total)}/{total}")

    all_embeddings = np.vstack(embeddings)
    print(f"✅ 特征提取完成。特征矩阵形状: {all_embeddings.shape}")
    return all_embeddings


def train_market_model_with_lora(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("🔥 训练市场影响预测模型 (基于 LoRA 语义特征)")
    print("="*60)

    target = "vol_spike"

    # 1. 数据清洗：确保文本和目标变量都不为空
    subset = df.dropna(subset=[target, "text", "vix_close"]).copy()
    print(f"有效样本数: {len(subset)}")

    # 2. 准备特征缓存 (避免每次运行都重新推理，节省时间)
    cache_file = MODEL_DIR / "lora_embeddings_cache.npy"

    # 检查缓存是否存在且大小匹配
    if cache_file.exists():
        cached_data = np.load(cache_file)
        if len(cached_data) == len(subset):
            print("⚡ 发现有效的特征缓存，直接加载...")
            text_features = cached_data
        else:
            print("⚠️ 缓存数据量不匹配，重新计算...")
            text_features = get_lora_embeddings(subset["text"].tolist(), LORA_MODEL_PATH)
            np.save(cache_file, text_features)
    else:
        print("Settings: 无缓存，开始计算特征...")
        text_features = get_lora_embeddings(subset["text"].tolist(), LORA_MODEL_PATH)
        np.save(cache_file, text_features)

    # 3. 准备数值特征
    numeric_cols = [
        "char_len", "word_count", "vix_close", "vix_prev_close",
        "vix_5d_mean", "vix_trend_5d", "vix_return_1d"
    ]
    # 过滤掉数据集中不存在的列
    valid_num_cols = [c for c in numeric_cols if c in subset.columns]
    print(f"使用的数值特征: {valid_num_cols}")

    num_data = subset[valid_num_cols].fillna(0).values

    # 标准化数值特征 (对逻辑回归很重要)
    scaler = StandardScaler()
    num_data_scaled = scaler.fit_transform(num_data)

    # 4. 特征融合: 文本向量 (768维) + 数值向量 (~7维)
    print("🔗 拼接特征向量...")
    X = np.hstack([text_features, num_data_scaled])
    y = subset[target].values

    # 5. 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6. 训练逻辑回归分类器
    print("🏋️ 开始训练分类器 (Logistic Regression)...")
    clf = LogisticRegression(
        max_iter=3000,          # 增加迭代次数以保证收敛
        class_weight="balanced", # 自动处理类别不平衡
        solver="lbfgs",
        C=1.0
    )
    clf.fit(X_train, y_train)

    # 7. 评估模型
    print("\n📊 评估结果:")
    proba = clf.predict_proba(X_test)[:, 1]

    # 自动寻找最佳阈值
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

    # 8. 保存所有必要的组件
    # 我们需要保存：分类器、数值特征的Scaler、以及数值列的名称
    model_packet = {
        "classifier": clf,
        "scaler": scaler,
        "numeric_cols": valid_num_cols,
        "threshold": float(best_threshold)
    }

    save_path = MODEL_DIR / "LoRA_market_impact_model.joblib"
    joblib.dump(model_packet, save_path)
    print(f"\n🎉 市场模型已保存至: {save_path}")

    # 单独保存阈值文件方便查看
    with open(MODEL_DIR / "LoRA_market_threshold.json", "w") as f:
        json.dump({"threshold": float(best_threshold)}, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 只有一个参数：是否强制重新计算特征（忽略缓存）
    parser.add_argument("--force-extract", action="store_true", help="强制重新提取特征，忽略缓存")
    args = parser.parse_args()

    # 如果强制更新，删除缓存文件
    if args.force_extract:
        cache_p = MODEL_DIR / "lora_embeddings_cache.npy"
        if cache_p.exists():
            os.remove(cache_p)
            print("已清除特征缓存。")

    # 加载数据
    df_all = load_dataset()

    # 运行训练
    train_market_model_with_lora(df_all)