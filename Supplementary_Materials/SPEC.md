# FedRiskAgent 宏观风险智能体

## 1. 项目概述

**FedRiskAgent** 是一款面向宏观经济领域的 AI 智能体原型，专注于美联储（FOMC）官方文档的智能分类及其对市场波动率（VIX）影响的预测。项目通过构建完整的 ETL 数据管道、Transformer 语义理解层与金融量化预测模型，展示了大语言模型在金融文档自动化处理与市场风险预警场景下的应用潜力。

**目标用户**：AI 产品经理、金融数据分析师、商业分析实习生。

## 2. 核心功能

- **智能分类**：基于 DeBERTa-v3-base 构建多分类模型，将 FOMC 文档自动归类至声明（Statement）、会议纪要（Minutes）、演讲稿（Speech）等 9 大类别。
- **风险预测**：融合文档语义特征与 VIX 技术指标，预测重大政策发布后市场是否出现异常波动（Volatility Spike）。
- **模型策略对比**：提供 TF-IDF 基线、LoRA 微调、全参数微调、线性探测（Linear Probe）四种训练范式的对比实验框架。
- **交互推理**：命令行实时演示，用户输入任意 FOMC 文本，即可获得文档类型判定及风险等级评估。

## 3. 技术栈

| 模块 | 技术选型 |
|:---|:---|
| **基础框架** | Python 3.10+, PyTorch |
| **预训练模型** | microsoft/deberta-v3-base, PEFT (LoRA) |
| **特征工程** | Scikit-learn (TF-IDF), Pandas, NumPy |
| **数据存储** | Parquet (高效压缩列式存储) |

## 4. 仓库目录结构

```text
FedRiskAgent-Github/
├── Supplementary Materials/          # 配套材料（简历面试专用）
│   ├── Ruijia YE_final slides.pptx  # 项目答辩 PPT
│   ├── Ruijia Ye_Project Report.pdf # 完整课程研究报告
│   └── SPEC.md                      # 需求规格文档
├── scripts/                          # 核心运行脚本
│   ├── prepare_datasets.py           # 数据清洗与特征工程
│   ├── train_models.py               # 模型训练主脚本（支持 --text-strategy 参数切换策略）
│   ├── predict_demo.py               # 交互式推理演示
│   └── visualize_results.py          # 训练可视化
├── models/                           # 模型配置与阈值
│   ├── configs/                      # 各策略模型的最优阈值 JSON
│   └── tokenizers/                   # 分词器配置
├── data/                             # 公共数据集目录
│   └── sample_data.csv               # 处理后数据样例
├── requirements.txt
├── SPEC.md                           # 本文档
└── README.md                         # 使用指引
```

> **注意**：训练权重（如 `.bin`, `.safetensors`）及原始大型 CSV/PDF 文件因超 GitHub 限制（>100MB），不在本仓库托管。可通过以下方案获取：
> 1. 运行 `python scripts/prepare_datasets.py` 重新生成处理后的数据（依赖原始数据来源）。
> 2. 修改 `train_models.py` 中的 `--lora-model` 参数，直接从 HuggingFace Hub 自动下载预训练权重进行增量训练。

## 5. 环境依赖

```bash
pip install -r requirements.txt
```

**核心依赖**：torch, transformers, peft, datasets, scikit-learn, pandas, numpy, matplotlib

## 6. 快速复现

```bash
# 1. 环境配置
pip install -r requirements.txt

# 2. 数据处理（需准备原始 FOMC 文档与 VIX 数据，或使用 data/sample_data.csv）
python scripts/prepare_datasets.py

# 3. 模型训练
# 策略一：LoRA 微调（推荐，参数高效）
python scripts/train_models.py --task all --text-strategy lora
# 策略二：TF-IDF 基线对比
python scripts/train_models.py --task text --text-strategy tfidf

# 4. 交互推理
python scripts/predict_demo.py
```

## 7. 数据集说明

- **来源**：FOMC 官方档案、Fed Scraper 网络爬取数据及公开 VIX 历史报价。
- **规模**：共处理 4,849 篇文档，时间跨度 1936 年至今，涵盖 9 大 FOMC 文件类型。
- **字段**：文档类型、发布日期、原文内容、VIX 收盘价、波动率技术指标等。

---

**项目归属**：本项目为香港科技大学（广州）**Language Agents 课程**独立实训成果。  
**简历定位**：适配 AI 商业化产品、数据分析、商业分析实习岗位简历配套项目展示。
