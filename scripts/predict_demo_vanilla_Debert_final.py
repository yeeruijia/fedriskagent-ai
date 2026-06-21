"""
Inference Demo for VIX_FOMC (Full Fine-Tune Version).
功能：
1. 加载全量微调的 DeBERTa 模型 (models/text_classifier_full_finetune)。
2. 演示文档分类。
3. 演示基于 Embeddings 的市场波动预测。
"""
import os
import json
import torch
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification

# ================= 路径配置 =================
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# 1. 指向全量微调的模型目录
FULL_MODEL_PATH = MODEL_DIR / "text_classifier_Vanilla"
# 2. 指向全量微调对应的市场模型
MARKET_MODEL_PATH = MODEL_DIR / "Vanilla_debert_market_impact_model.joblib"

def load_system():
    print("\n🚀 正在初始化 FOMC 分析系统 (Full Fine-Tune 版)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")

    # --- 1. 加载 Label Mapping ---
    mapping_path = FULL_MODEL_PATH / "label_mapping.json"
    if not mapping_path.exists():
        print(f"❌ 错误: 找不到 {mapping_path}")
        print("请确认已运行过 'train_models_Pure_Debert_final.py' 并成功保存模型。")
        return None

    with open(mapping_path, 'r') as f:
        label2id = json.load(f)
    id2label = {int(v): k for k, v in label2id.items()}

    # --- 2. 加载 DeBERTa 模型 ---
    print("Loading Fine-Tuned DeBERTa Models...", end=" ")
    try:
        # A. 加载分词器
        tokenizer = AutoTokenizer.from_pretrained(str(FULL_MODEL_PATH))

        # B. 分类用模型 (AutoModelForSequenceClassification)
        # 用于输出文档标签 (e.g., FOMC_STATEMENT)
        cls_model = AutoModelForSequenceClassification.from_pretrained(str(FULL_MODEL_PATH))
        cls_model.to(device).eval()

        # C. 特征提取用模型 (AutoModel)
        # 用于提取 768维 Embedding 给市场模型
        # AutoModel 会自动加载 transformer 主体权重，忽略 classifier head
        emb_model = AutoModel.from_pretrained(str(FULL_MODEL_PATH))
        emb_model.to(device).eval()

        print("✅ OK")
    except Exception as e:
        print(f"\n❌ Failed to load DeBERTa: {e}")
        return None

    # --- 3. 加载市场模型包 ---
    print("Loading Market Impact Model...", end=" ")
    market_packet = None
    try:
        if MARKET_MODEL_PATH.exists():
            loaded = joblib.load(MARKET_MODEL_PATH)
            if isinstance(loaded, dict) and 'classifier' in loaded:
                market_packet = loaded
                print("✅ OK")
            else:
                print("\n❌ Error: 市场模型文件格式不正确 (缺少 classifier 键)。")
        else:
            print(f"\n⚠️ Warning: 未找到市场模型文件: {MARKET_MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ Warning: Market model load failed: {e}")

    return {
        'cls_model': cls_model,      # 用于文档分类
        'emb_model': emb_model,      # 用于提取特征
        'tokenizer': tokenizer,
        'market_packet': market_packet, # 包含 classifier, scaler, threshold
        'id2label': id2label,
        'device': device
    }

def get_single_embedding(system, text):
    """提取单条文本的 Embedding (复现训练逻辑)"""
    tokenizer = system['tokenizer']
    model = system['emb_model']
    device = system['device']

    # 这里的 max_length 要与训练时保持一致，通常 512 或 1024
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        # 提取 [CLS] 向量 (batch_size=1, seq_len, hidden) -> (1, hidden)
        cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()

    return cls_embedding # Shape: (1, 768)

def predict_text(system, text):
    if not text or len(text.strip()) < 5:
        return

    # --- 1. 文档分类 (使用 cls_model) ---
    inputs = system['tokenizer'](text, return_tensors="pt", truncation=True, max_length=512).to(system['device'])
    with torch.no_grad():
        outputs = system['cls_model'](**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=1)
        confidence, pred_idx = torch.max(probs, dim=1)
        pred_label = system['id2label'][pred_idx.item()]

    print("\n" + "="*50)
    print(f"📄 文档分析报告 (Full Fine-Tune)")
    print("="*50)
    print(f"🏷️  识别类别:  \033[1;34m{pred_label.upper()}\033[0m")
    print(f"🔒 置信度:     {confidence.item():.2%}")

    # --- 2. 市场风险预测 (使用 emb_model + sklearn classifier) ---
    print("\n" + "-"*50)
    print(f"📈 市场风险预测 (VIX Impact)")
    print("-"*50)

    pkt = system['market_packet']
    if pkt:
        try:
            # A. 提取文本特征 (Embedding)
            text_emb = get_single_embedding(system, text) # Shape (1, 768)

            # B. 准备数值特征 (必须与训练时的列一致)
            # 模拟数据 (实际应用中需接入 API)
            input_features = {
                'char_len': len(text),
                'word_count': len(text.split()),
                'vix_close': 20.0,
                'vix_prev_close': 20.0,
                'vix_5d_mean': 20.0,
                'vix_trend_5d': 0.0,
                'vix_return_1d': 0.0
            }

            # 按照训练时的列顺序提取数值
            req_cols = pkt.get('numeric_cols', [])
            if not req_cols:
                # 容错默认值
                req_cols = ['char_len', 'word_count', 'vix_close', 'vix_prev_close', 'vix_5d_mean', 'vix_trend_5d', 'vix_return_1d']

            num_values = [[input_features.get(c, 0) for c in req_cols]] # Shape (1, 7)

            # C. 数值标准化 (使用训练好的 Scaler)
            scaler = pkt['scaler']
            num_scaled = scaler.transform(num_values)

            # D. 拼接特征 (Embedding + Scaled Numeric)
            X_input = np.hstack([text_emb, num_scaled])

            # E. 预测
            clf = pkt['classifier']
            market_prob = clf.predict_proba(X_input)[0][1]
            threshold = pkt['threshold']

            print(f"📊 波动概率:   {market_prob:.2%}")
            print(f"🎯 判定阈值:   {threshold:.4f}")

            if market_prob >= threshold:
                print(f"\n⚠️  \033[1;31m[HIGH ALERT] 预计市场剧烈波动!\033[0m")
            else:
                print(f"\n✅  \033[1;32m[LOW RISK] 市场平稳。\033[0m")

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"⚠️ 无法运行市场模型: {e}")
    else:
        print("⚠️ (市场模型未加载)")

if __name__ == "__main__":
    sys = load_system()
    if sys:
        # 演示用例
        sample = "The Federal Open Market Committee decided to raise the target range for the federal funds rate."
        print(f"\n自动演示输入: {sample[:60]}...")
        predict_text(sys, sample)

        while True:
            print("\n" + "~"*50)
            user_text = input("请输入 FOMC 文本 (输入 'q' 退出): ")
            if user_text.lower() in ['q', 'quit', 'exit']:
                break
            predict_text(sys, user_text)