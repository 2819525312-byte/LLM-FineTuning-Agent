"""
LLM 微调与多智能体协作系统 — 统一入口

用法:
  python main.py finetune       — 执行 LoRA 微调
  python main.py agent          — 启动 FastAPI + Streamlit
  python main.py agent-cli      — 命令行模式运行 Agent
  python main.py evaluate       — 评估微调效果
"""

import sys
import logging
import subprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("main")


def cmd_finetune():
    """执行 LoRA/QLoRA 微调"""
    from data_preprocess import prepare_dataset
    from lora_finetune import finetune

    logger.info("=" * 60)
    logger.info("ChatGLM3-6B QLoRA 微调")
    logger.info(f"LoRA rank={__import__('config').LORA_RANK} | 4-bit={__import__('config').USE_4BIT} | epochs={__import__('config').NUM_EPOCHS}")
    logger.info("=" * 60)

    ds = prepare_dataset()
    finetune(ds)


def cmd_agent():
    """启动 Web 服务（API + UI）"""
    import threading
    import uvicorn
    import config

    def run_api():
        uvicorn.run("api:app", host=config.API_HOST, port=config.API_PORT)

    logger.info(f"启动 FastAPI → http://{config.API_HOST}:{config.API_PORT}/docs")
    logger.info(f"启动 Streamlit → 请运行: streamlit run ui.py")

    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()

    # 启动 Streamlit
    subprocess.run(["streamlit", "run", "ui.py", "--server.port", "8501"])


def cmd_agent_cli():
    """命令行 Agent 演示"""
    from agent_graph import run_agent_pipeline

    requirement = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else \
        "用 Python 写一个函数，读取 CSV 文件并计算每列的均值和标准差"

    logger.info(f"需求: {requirement}")
    result = run_agent_pipeline(requirement)

    print("\n" + "=" * 60)
    print("生成代码:")
    print("=" * 60)
    print(result["code"][:1500])

    print("\n" + "=" * 60)
    print("审查结果:")
    print("=" * 60)
    if result["review"]:
        print(result["review"]["verdict"])
        for f in result["review"].get("findings", []):
            print(f"  [{f['severity'].upper()}] {f['message']}")

    print(f"\n执行历史: {' → '.join(result['history'])}")


def cmd_evaluate():
    """评估微调效果"""
    from evaluate import run_evaluation
    run_evaluation()


USAGE = """
LLM 微调与多智能体协作系统

用法:
  python main.py finetune       — 执行 QLoRA 微调
  python main.py agent          — 启动 FastAPI + Streamlit
  python main.py agent-cli [需求] — 命令行运行多 Agent
  python main.py evaluate       — 评估微调效果

示例:
  python main.py agent-cli "用 Python 写一个多线程下载器"
"""

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(USAGE)
    else:
        cmd = sys.argv[1]
        {
            "finetune": cmd_finetune,
            "agent": cmd_agent,
            "agent-cli": cmd_agent_cli,
            "evaluate": cmd_evaluate,
        }.get(cmd, lambda: print(f"未知命令: {cmd}\n{USAGE}"))()
