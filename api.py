"""
FastAPI 后端接口
- Agent 任务提交与状态查询
- 模型信息接口
"""

import logging
import time
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent_graph import run_agent_pipeline
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api")

# ========== 请求 / 响应模型 ==========

class RequirementRequest(BaseModel):
    requirement: str
    max_retries: int = config.AGENT_MAX_RETRIES


class AgentResponse(BaseModel):
    task_id: str
    requirement: str
    code: str
    review_verdict: str
    review_issues: int
    retries: int
    history: list
    elapsed_seconds: float


class HealthResponse(BaseModel):
    status: str
    agent_framework: str
    max_retries: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("多智能体系统启动")
    yield
    logger.info("多智能体系统关闭")


app = FastAPI(
    title="LLM 微调与多智能体协作系统",
    description="ChatGLM3 LoRA 微调 + LangGraph 多 Agent 协作",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="running",
        agent_framework="LangGraph + 3 Agent (Planning → Coding → Review → Fix)",
        max_retries=config.AGENT_MAX_RETRIES,
    )


@app.post("/agent/run", response_model=AgentResponse)
def run_agent_task(req: RequirementRequest):
    """提交需求，运行多 Agent 协作"""
    if not req.requirement.strip():
        raise HTTPException(400, "需求不能为空")

    t0 = time.time()
    try:
        result = run_agent_pipeline(req.requirement)
    except Exception as e:
        logger.exception("Agent 执行失败")
        raise HTTPException(500, f"Agent 执行失败: {e}")

    elapsed = round(time.time() - t0, 2)

    return AgentResponse(
        task_id=f"task_{int(t0)}",
        requirement=req.requirement,
        code=result["code"],
        review_verdict=result["review"]["verdict"] if result["review"] else "N/A",
        review_issues=result["review"]["summary"]["total_issues"] if result["review"] else 0,
        retries=result["retries"],
        history=result["history"],
        elapsed_seconds=elapsed,
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.API_HOST, port=config.API_PORT)
