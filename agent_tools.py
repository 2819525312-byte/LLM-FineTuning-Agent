"""
Agent 工具集 — 多智能体可调用的工具函数
包括代码生成、审查规则、需求解析等
"""

import re
import json
import logging
from typing import List, Dict

logger = logging.getLogger(__name__)

# ============================================================
# 代码审查规则库
# ============================================================
REVIEW_RULES = {
    "security": [
        {"pattern": r"eval\(", "severity": "high", "msg": "禁止使用 eval()，存在代码注入风险"},
        {"pattern": r"exec\(", "severity": "high", "msg": "禁止使用 exec()，存在代码注入风险"},
        {"pattern": r"os\.system\(", "severity": "medium", "msg": "os.system() 存在命令注入风险，建议使用 subprocess.run()"},
        {"pattern": r"password\s*=\s*['\"][^'\"]+['\"]", "severity": "high", "msg": "密码不应硬编码在代码中，请使用环境变量"},
        {"pattern": r"SELECT.*\%.*FROM", "severity": "high", "msg": "检测到可能的 SQL 注入风险，请使用参数化查询"},
    ],
    "performance": [
        {"pattern": r"for\s+\w+\s+in\s+range\(len\(", "severity": "low", "msg": "建议使用 enumerate() 代替 range(len())"},
        {"pattern": r"\.append\(.*\)\s*$.*\.append", "severity": "low", "msg": "多个 append 建议改用列表推导式或 extend"},
        {"pattern": r"pd\.read_csv\([^)]+\)\s*\n\s*\.\.\.", "severity": "info", "msg": "大文件建议指定 dtype 和 usecols 优化内存"},
    ],
    "style": [
        {"pattern": r"def\s+\w+\(\):\s*pass", "severity": "info", "msg": "空函数请添加 TODO 注释或实现"},
        {"pattern": r"except\s*:", "severity": "medium", "msg": "不建议裸 except，应指定具体异常类型"},
        {"pattern": r"[^\x00-\x7F]+", "severity": "info", "msg": "建议统一使用英文注释（国际化最佳实践）"},
    ],
}


def parse_requirement(requirement: str) -> dict:
    """需求分析 Agent 工具：解析用户需求为结构化任务"""
    return {
        "title": requirement[:80],
        "language": "python" if "python" in requirement.lower() else "general",
        "complexity": "medium" if len(requirement) > 50 else "simple",
        "keywords": re.findall(r'[\w一-鿿]+', requirement)[:10],
    }


def generate_code(parsed_requirement: dict, style: str = "production") -> dict:
    """代码生成 Agent 工具：基于结构化需求生成代码框架"""
    title = parsed_requirement.get("title", "")
    language = parsed_requirement.get("language", "python")

    if language == "python":
        template = f'''"""
{title}
自动生成于多智能体协作系统
"""

import logging
from typing import Optional, List, Dict

logger = logging.getLogger(__name__)


class Solution:
    """基于需求自动生成的解决方案类"""

    def __init__(self):
        self.initialized = True
        logger.info("Solution initialized")

    def execute(self, *args, **kwargs) -> Dict:
        """执行主逻辑"""
        result = {{"status": "success", "message": "任务完成"}}
        logger.info(f"执行结果: {{result}}")
        return result


if __name__ == "__main__":
    solution = Solution()
    result = solution.execute()
    print(result)
'''
    else:
        template = f"// TODO: {title}\n"

    return {
        "code": template,
        "language": language,
        "estimated_lines": len(template.split("\n")),
    }


def review_code(code: str) -> Dict:
    """代码审查 Agent 工具：多维度审查代码"""
    findings = []

    for category, rules in REVIEW_RULES.items():
        for rule in rules:
            if re.search(rule["pattern"], code):
                findings.append({
                    "category": category,
                    "severity": rule["severity"],
                    "message": rule["msg"],
                })

    # 统计
    severity_count = {"high": 0, "medium": 0, "low": 0, "info": 0}
    for f in findings:
        severity_count[f["severity"]] += 1

    passed = severity_count["high"] == 0

    return {
        "passed": passed,
        "findings": findings,
        "summary": {
            "total_issues": len(findings),
            "high": severity_count["high"],
            "medium": severity_count["medium"],
            "low": severity_count["low"],
            "info": severity_count["info"],
        },
        "verdict": "✅ 审查通过" if passed else f"❌ 发现 {len(findings)} 个问题，其中 {severity_count['high']} 个高危"
    }


def fix_code(code: str, review_findings: List[dict]) -> str:
    """代码修复 Agent 工具：根据审查结果修复代码"""
    fixed = code
    for finding in review_findings:
        if "eval(" in finding.get("message", ""):
            fixed = fixed.replace("eval(", "# FIXED: removed eval — use safe parsing instead\n# eval(")
        if "exec(" in finding.get("message", ""):
            fixed = fixed.replace("exec(", "# FIXED: removed exec — use safe parsing instead\n# exec(")
    return fixed
