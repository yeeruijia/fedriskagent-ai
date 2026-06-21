完整项目报告、答辩 PPT 与项目规格文档存放于 Supplementary Materials 文件夹，包含系统架构、实验指标与项目演示。

# FedRiskAgent

基于大语言模型的 FOMC 文档智能分类与 VIX 市场波动预测系统。

## 1. 项目概述

本项目旨在构建一个面向宏观经济领域的 AI 原型系统，模拟金融分析师对美联储政策文档的处理流程。系统通过 Transformer 模型实现文档自动归类，并结合市场历史数据预测政策发布后的潜在风险。

**核心价值**：展示 LLM 在非结构化金融文档处理及量化因子构建中的应用能力。

## 2. 快速开始

```bash
# 克隆仓库
git clone https://github.com/your_username/FedRiskAgent.git
cd FedRiskAgent

# 安装依赖
pip install -r requirements.txt

# 启动交互演示
python scripts/predict_demo.py
```

## 3. 核心脚本

| 脚本 | 功能说明 |
|:---|:---|
| `prepare_datasets.py` | ETL 数据清洗与 VIX 指标融合 |
| `train_models.py` | 模型训练（支持 `--text-strategy lora/tfidf/vanilla/full`） |
| `predict_demo.py` | 命令行实时推理演示 |

**训练示例**：

```bash
# 训练 LoRA 微调模型
python scripts/train_models.py --task all --text-strategy lora
```

## 4. 仓库结构

```
FedRiskAgent/
├── Supplementary Materials/    # 简历配套材料（PPT/报告/规格文档）
├── scripts/                   # 核心代码
├── models/                    # 模型配置与阈值
├── data/                      # 数据样例
└── requirements.txt
```

## 5. 配套文档

详细的系统设计、实验参数、评估结果请参考 `Supplementary Materials/` 文件夹下的 **项目答辩 PPT** 及 **完整研究报告 PDF**。

## 6. 技术栈

Python, PyTorch, DeBERTa-v3-base, PEFT, Scikit-learn.

## 7. 数据说明

原始训练数据与模型权重文件因体积限制未包含在仓库中。运行 `prepare_datasets.py` 可基于公开数据源重新生成处理流程，或参考 [HuggingFace Hub](https://huggingface.co/microsoft/deberta-v3-base) 获取预训练模型。

---

**免责声明**：本项目仅供学习研究使用，不构成任何投资建议。
