"""
Streamlit 可视化面板
实时展示多 Agent 协作过程
"""

import time
import logging
import streamlit as st
from agent_graph import run_agent_pipeline
from agent_tools import REVIEW_RULES

logging.basicConfig(level=logging.INFO)

st.set_page_config(
    page_title="多智能体协作系统",
    page_icon="🤖",
    layout="wide",
)

# ========== 侧边栏 ==========
with st.sidebar:
    st.title("🤖 多智能体协作")
    st.markdown("---")
    st.markdown("""
    ### Agent 工作流

    1. 🧠 **PlanningAgent** — 需求分析
    2. 💻 **CodingAgent** — 代码生成
    3. 🔍 **ReviewAgent** — 代码审查
    4. 🔧 **FixAgent** — 自动修复
    5. ✅ 输出最终结果

    ---
    ### 审查维度
    """)
    tabs = st.tabs(["安全", "性能", "风格"])
    with tabs[0]:
        for r in REVIEW_RULES["security"]:
            st.caption(f"• {r['msg']}")
    with tabs[1]:
        for r in REVIEW_RULES["performance"]:
            st.caption(f"• {r['msg']}")
    with tabs[2]:
        for r in REVIEW_RULES["style"]:
            st.caption(f"• {r['msg']}")

# ========== 主界面 ==========
st.title("🤖 LLM 微调与多智能体协作系统")
st.caption("ChatGLM3 LoRA 微调 + LangGraph 多 Agent 自动化编码")

# 预设示例
col1, col2, col3 = st.columns(3)
examples = [
    "用 Python 写一个读取 CSV 并计算统计指标的脚本",
    "实现一个简单的 REST API，支持用户的增删改查",
    "写一个多线程下载器，支持断点续传和进度显示",
]

selected = None
with col1:
    if st.button("📊 示例1: 数据分析", use_container_width=True):
        selected = examples[0]
with col2:
    if st.button("🌐 示例2: REST API", use_container_width=True):
        selected = examples[1]
with col3:
    if st.button("📥 示例3: 下载器", use_container_width=True):
        selected = examples[2]

# 需求输入
requirement = st.text_area(
    "📝 输入你的需求",
    value=selected if selected else "用 Python 写一个函数，读取 CSV 文件并计算每列的均值和标准差",
    height=100,
    placeholder="描述你想要实现的功能...",
)

if st.button("🚀 启动多 Agent 协作", type="primary", use_container_width=True):
    if not requirement.strip():
        st.error("请输入需求描述")
    else:
        # 进度可视化
        progress_placeholder = st.empty()
        status_placeholder = st.empty()

        with st.spinner("多智能体协作中..."):
            progress_placeholder.progress(0, "🧠 PlanningAgent 分析需求...")
            time.sleep(0.3)

            progress_placeholder.progress(25, "💻 CodingAgent 生成代码...")
            time.sleep(0.3)

            progress_placeholder.progress(50, "🔍 ReviewAgent 审查代码...")
            time.sleep(0.3)

            result = run_agent_pipeline(requirement)

            progress_placeholder.progress(75, "🔧 FixAgent 修复问题...")
            time.sleep(0.3)

            progress_placeholder.progress(100, "✅ 协作完成!")

        # 显示结果
        st.success(f"✅ 多 Agent 协作完成！耗时 {time.time():.0f}s | 重试 {result['retries']} 次")

        tab1, tab2, tab3 = st.tabs(["💻 生成的代码", "🔍 审查结果", "📋 执行历史"])

        with tab1:
            st.code(result["code"], language="python")

        with tab2:
            if result["review"]:
                review = result["review"]
                col_metrics = st.columns(4)
                s = review["summary"]
                col_metrics[0].metric("总问题", s["total_issues"])
                col_metrics[1].metric("高危", s["high"], delta="需修复" if s["high"] > 0 else "无")
                col_metrics[2].metric("中危", s["medium"])
                col_metrics[3].metric("提示", s["low"] + s["info"])
                st.info(review["verdict"])

                if review["findings"]:
                    for f in review["findings"]:
                        level = {"high": "🔴", "medium": "🟡", "low": "🟢", "info": "ℹ️"}
                        st.text(f"{level.get(f['severity'], '•')} [{f['category']}] {f['message']}")

        with tab3:
            for i, step in enumerate(result["history"]):
                emoji = ["🧠", "💻", "🔍", "🔧", "✅"][i % 5]
                st.markdown(f"{emoji} {step}")

# 页脚
st.markdown("---")
st.caption("Powered by LangGraph + ChatGLM3 (LoRA) | Multi-Agent Collaboration Framework")
