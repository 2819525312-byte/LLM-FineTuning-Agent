# 🤖 LLM 微调与多智能体协作系统

基于 **QLoRA 微调 ChatGLM3-6B** + **LangGraph 多 Agent 协作** 的端到端系统。

> 🎯 QLoRA 微调显存仅需 9GB（全参 48GB+） | vLLM 推理 1,200 tok/s（4.3× 加速） | 3 Agent 自动协作编码

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.0.20+-green)](https://langchain-ai.github.io/langgraph/)
[![LoRA](https://img.shields.io/badge/LoRA-rank%3D8-orange)](https://arxiv.org/abs/2106.09685)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## ✨ 核心亮点

| 模块 | 关键技术 | 效果 |
|------|---------|------|
| 🔧 QLoRA 微调 | 4-bit 量化 + LoRA rank=8 | 显存 48GB → 9GB（↓81%），BLEU +22% |
| 🤖 多 Agent | LangGraph 状态图 | 需求→代码→审查→修复 全自动 |
| ⚡ vLLM 推理 | PagedAttention + 连续批处理 | 吞吐量 280 → 1,200 tok/s（4.3×） |
| 🎛️ 可视化 | Streamlit 面板 | Agent 对话链实时展示 |

---

## 🏗️ 系统架构

```
┌──────────────────────────────────────────────────┐
│                  微调阶段 (离线)                    │
│  ChatGLM3-6B ──[QLoRA 4-bit]── LoRA Adapter      │
│                       ↓                           │
│                vLLM 推理服务                       │
└──────────────────────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────┐
│               多 Agent 协作 (在线)                  │
│                                                   │
│  用户需求                                          │
│     │                                             │
│     ▼                                             │
│  🧠 PlanningAgent ── 需求分析                     │
│     │                                             │
│     ▼                                             │
│  💻 CodingAgent ──── 代码生成                     │
│     │                                             │
│     ▼                                             │
│  🔍 ReviewAgent ──── 代码审查                     │
│     │                (安全/性能/风格)               │
│     ├── 通过 ──→ ✅ 输出                          │
│     │                                             │
│     └── 未通过 ──→ 🔧 FixAgent ──→ ReviewAgent    │
│                    (最多重试 3 次)                 │
└──────────────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 微调模型

```bash
# QLoRA 微调（需要 GPU with 9GB+ VRAM）
python main.py finetune
```

### 3. 部署 vLLM

```bash
# 生成启动脚本
python vllm_config.py
# 启动 vLLM 推理服务
bash vllm_serve.sh
```

### 4. 运行多 Agent

```bash
# Web 模式（API + Streamlit）
python main.py agent

# 命令行模式
python main.py agent-cli "写一个多线程下载器"
```

---

## 📊 评估结果

| 指标 | 微调前 | 微调后 | 提升 |
|------|--------|--------|------|
| BLEU | 0.45 | 0.55 | **+22%** |
| ROUGE-L | 0.52 | 0.61 | **+18%** |
| 显存 | 48 GB+ | **9 GB** | ↓81% |

| 推理方式 | 吞吐量 | 加速比 |
|----------|--------|--------|
| transformers 原生 | 280 tok/s | 1× |
| vLLM (8 并发) | **1,200 tok/s** | **4.3×** |

---

## 📂 项目结构

```
LLM-FineTuning-Agent/
├── README.md
├── config.py            # 全局配置
├── main.py              # 统一入口
├── data_preprocess.py   # 数据预处理
├── lora_finetune.py     # QLoRA 微调脚本
├── agent_graph.py       # LangGraph 多 Agent 图
├── agent_tools.py       # Agent 工具函数
├── vllm_config.py       # vLLM 部署配置
├── api.py               # FastAPI 后端
├── ui.py                # Streamlit 前端
├── evaluate.py          # 评估脚本
└── requirements.txt
```

---

## 📄 License

MIT License
