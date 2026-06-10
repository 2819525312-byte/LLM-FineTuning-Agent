"""
LLM 微调与多智能体协作系统 — 全局配置
"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
LORA_DIR = OUTPUT_DIR / "lora_weights"

DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ========== 模型配置 ==========
MODEL_NAME = "THUDM/chatglm3-6b"
TRUST_REMOTE_CODE = True

# ========== LoRA 微调参数 ==========
LORA_RANK = 8               # LoRA 秩
LORA_ALPHA = 32             # 缩放参数
LORA_DROPOUT = 0.1          # Dropout
LORA_TARGET_MODULES = ["query_key_value"]  # ChatGLM3 注意力层

# ========== QLoRA 量化 ==========
USE_4BIT = True             # 4-bit 量化
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_4BIT_QUANT_TYPE = "nf4"

# ========== 训练参数 ==========
BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 4
LEARNING_RATE = 2e-4
NUM_EPOCHS = 3
MAX_LENGTH = 1024
WARMUP_RATIO = 0.03
LOGGING_STEPS = 50
SAVE_STEPS = 500

# ========== Agent 配置 ==========
AGENT_MAX_RETRIES = 3       # Agent 任务失败最大重试次数
AGENT_TIMEOUT = 120         # 单 Agent 超时（秒）

# ========== vLLM 推理服务 ==========
VLLM_MODEL_PATH = str(LORA_DIR / "merged")
VLLM_HOST = "0.0.0.0"
VLLM_PORT = 8000
VLLM_MAX_MODEL_LEN = 4096
VLLM_GPU_MEMORY = 0.9       # GPU 显存利用率

# ========== API 配置 ==========
API_HOST = "0.0.0.0"
API_PORT = 7860
