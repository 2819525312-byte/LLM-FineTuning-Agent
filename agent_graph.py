"""
LangGraph 多智能体状态图
流程：需求分析 → 代码生成 → 代码审查 → [修复 → 再审查] → 完成

Agent 角色：
  PlanningAgent  — 需求分析，拆解任务
  CodingAgent   — 代码生成
  ReviewAgent   — 代码审查（安全/性能/风格三维度）
  FixAgent      — 根据审查意见修复代码
"""

import logging
from typing import TypedDict, List, Optional, Annotated
from enum import Enum
import operator

from langgraph.graph import StateGraph, END

from agent_tools import (
    parse_requirement,
    generate_code,
    review_code,
    fix_code,
)

import config

logger = logging.getLogger(__name__)


# ============================================================
# Agent 状态定义
# ============================================================
class AgentState(TypedDict):
    """多智能体共享状态 — 在 Agent 间流转"""
    requirement: str                    # 用户需求
    parsed_task: Optional[dict]         # 解析后的任务
    generated_code: Optional[str]       # 生成的代码
    review_result: Optional[dict]       # 审查结果
    fixed_code: Optional[str]           # 修复后的代码
    retry_count: int                    # 当前重试次数
    history: Annotated[List[str], operator.add]  # Agent 执行历史
    final_output: Optional[str]         # 最终输出


# ============================================================
# Agent 节点
# ============================================================

def planning_agent(state: AgentState) -> AgentState:
    """规划 Agent：需求分析"""
    logger.info("=" * 40)
    logger.info("🧠 PlanningAgent: 分析需求...")

    task = parse_requirement(state["requirement"])
    state["parsed_task"] = task
    state["history"] = [f"PlanningAgent: 解析需求 → {task['title'][:50]}..."]

    logger.info(f"  标题: {task['title']}")
    logger.info(f"  语言: {task['language']} | 复杂度: {task['complexity']}")
    return state


def coding_agent(state: AgentState) -> AgentState:
    """编码 Agent：代码生成"""
    logger.info("=" * 40)
    logger.info("💻 CodingAgent: 生成代码...")

    task = state["parsed_task"]
    result = generate_code(task)
    code = result["code"]

    state["generated_code"] = code
    state["history"] = [f"CodingAgent: 生成 {result['estimated_lines']} 行 {result['language']} 代码"]

    logger.info(f"  生成 {result['estimated_lines']} 行 {result['language']} 代码")
    return state


def review_agent(state: AgentState) -> AgentState:
    """审查 Agent：代码审查"""
    logger.info("=" * 40)
    logger.info("🔍 ReviewAgent: 审查代码...")

    code = state["generated_code"] or ""
    result = review_code(code)

    state["review_result"] = result
    state["history"] = [f"ReviewAgent: {result['verdict']} "
                         f"(高{result['summary']['high']}/中{result['summary']['medium']}"
                         f"/低{result['summary']['low']}/提示{result['summary']['info']})"]

    logger.info(f"  {result['verdict']}")
    for f in result["findings"]:
        logger.info(f"    [{f['severity'].upper()}] {f['message']}")
    return state


def fix_agent(state: AgentState) -> AgentState:
    """修复 Agent：根据审查意见修复"""
    logger.info("=" * 40)
    logger.info("🔧 FixAgent: 修复代码...")

    code = state["generated_code"]
    findings = state["review_result"]["findings"] if state["review_result"] else []

    if findings:
        fixed = fix_code(code, findings)
        state["fixed_code"] = fixed
        state["generated_code"] = fixed  # 更新代码用于后续审查
        state["retry_count"] += 1
        state["history"] = [f"FixAgent: 修复了 {len(findings)} 个问题 (第 {state['retry_count']} 次修复)"]
        logger.info(f"  修复了 {len(findings)} 个问题")
    else:
        state["history"] = ["FixAgent: 无需修复"]

    return state


def finalize_agent(state: AgentState) -> AgentState:
    """汇总 Agent：输出最终结果"""
    logger.info("=" * 40)
    logger.info("✅ 多 Agent 协作完成")

    final = {
        "requirement": state["requirement"],
        "code": state["generated_code"],
        "review_summary": state["review_result"].get("summary") if state["review_result"] else None,
        "retries": state["retry_count"],
        "history": state["history"],
    }

    state["final_output"] = (
        f"## 需求\n{final['requirement']}\n\n"
        f"## 生成代码\n```python\n{final['code'][:2000]}\n```\n\n"
        f"## 审查结果\n{state['review_result'].get('verdict') if state['review_result'] else 'N/A'}\n\n"
        f"## 协作记录\n" + "\n".join(f"- {h}" for h in state["history"])
    )

    logger.info(state["final_output"][:1000])
    return state


# ============================================================
# 路由函数
# ============================================================

def should_retry(state: AgentState) -> str:
    """判断是否需要修复重试"""
    review = state["review_result"]
    if review is None:
        return "fix"

    has_issues = review["summary"]["total_issues"] > 0
    under_max_retries = state["retry_count"] < config.AGENT_MAX_RETRIES

    if has_issues and under_max_retries:
        logger.info(f"  发现 {review['summary']['total_issues']} 个问题，进入修复流程...")
        return "fix"
    return "finalize"


# ============================================================
# 构建 Agent 图
# ============================================================

def build_agent_graph() -> StateGraph:
    """构建 LangGraph 多智能体状态图

    图结构：
        planning → coding → review ──┬── fix → review（循环最多 3 次）
                                     └── finalize → END
    """
    workflow = StateGraph(AgentState)

    # 添加节点
    workflow.add_node("planning", planning_agent)
    workflow.add_node("coding", coding_agent)
    workflow.add_node("review", review_agent)
    workflow.add_node("fix", fix_agent)
    workflow.add_node("finalize", finalize_agent)

    # 设置入口
    workflow.set_entry_point("planning")

    # 设置边
    workflow.add_edge("planning", "coding")
    workflow.add_edge("coding", "review")

    # 条件边：审查 → 修复循环 或 完成
    workflow.add_conditional_edges(
        "review",
        should_retry,
        {"fix": "fix", "finalize": "finalize"}
    )
    workflow.add_edge("fix", "review")  # 修复后重回审查
    workflow.add_edge("finalize", END)

    return workflow


def run_agent_pipeline(requirement: str) -> dict:
    """运行多智能体协作链路

    Args:
        requirement: 用户需求描述

    Returns:
        包含代码、审查、历史记录的完整结果
    """
    workflow = build_agent_graph()
    app = workflow.compile()

    initial_state: AgentState = {
        "requirement": requirement,
        "parsed_task": None,
        "generated_code": None,
        "review_result": None,
        "fixed_code": None,
        "retry_count": 0,
        "history": [],
        "final_output": None,
    }

    logger.info(f"🚀 多 Agent 协作开始 — 需求: {requirement[:80]}...")
    result = app.invoke(initial_state)

    return {
        "code": result["generated_code"],
        "review": result["review_result"],
        "history": result["history"],
        "retries": result["retry_count"],
        "final_output": result["final_output"],
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_req = "用 Python 写一个函数，读取 CSV 文件并计算每列的均值和标准差"
    result = run_agent_pipeline(test_req)

    print("\n" + "=" * 60)
    print("最终输出:")
    print("=" * 60)
    print(result["final_output"])
