"""
数据预处理模块
- 加载中文客服对话数据集
- 格式化为 ChatGLM3 微调格式
- 划分训练集/验证集
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

import config

logger = logging.getLogger(__name__)


# ============================================================
# 内置示例训练数据（中文客服多轮对话）
# 实际使用时替换为完整数据集（如 BELLE、Firefly 等）
# ============================================================
SAMPLE_DATA = [
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "我的订单什么时候能发货？",
        "output": "您好！您的订单将在付款后 1-3 个工作日内发货。您可以在「我的订单」页面查看实时物流状态。如果超过 3 天仍未发货，请联系人工客服处理。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "我要退货，怎么操作？",
        "output": "您好！退货流程如下：1) 在「我的订单」点击「申请退货」；2) 填写退货原因并提交；3) 审核通过后系统会发送退货地址；4) 寄回商品并填写运单号。退款将在仓库签收后 3 个工作日内退回原支付方式。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "优惠券过期了还能用吗？",
        "output": "非常抱歉，优惠券过期后将无法使用。建议您关注平台活动页面，及时领取和使用新的优惠券。如果有特殊情况，您可以联系人工客服尝试申请延期处理。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "我买的商品有质量问题",
        "output": "非常抱歉给您带来不便！如果商品存在质量问题，请您在「我的订单」中提交「质量问题退货」申请，并上传商品问题的清晰照片。我们会在 24 小时内审核处理，支持全额退款或换货，运费由我们承担。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "快递显示签收了但我没收到货",
        "output": "您好，这种情况可能是快递员代为签收或误操作导致。建议您先检查小区快递柜/代收点，或联系快递员确认。如果 24 小时内仍未找到，请提交「未收到货」工单，我们会协调物流方重新配送或办理退款。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "能不能改收货地址？",
        "output": "您好！订单未发货前可以修改收货地址，请在「我的订单」中点击「修改地址」进行操作。如果订单已发货，您可以联系快递公司尝试转寄，或申请拦截后重新发货。超过 48 小时未处理的订单建议取消后重新下单。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "哪些商品支持七天无理由退货？",
        "output": "您好！大部分商品都支持七天无理由退货，但以下商品除外：1) 个性化定制商品；2) 鲜活易腐商品；3) 在线下载的数字化商品；4) 已拆封的食品、保健品等。具体请以商品详情页标注为准。退货商品需保持完好不影响二次销售。"
    },
    {
        "instruction": "你是一个专业的客服助手，请根据用户的问题给出准确、友好的回答。",
        "input": "如何查看我的会员等级和权益？",
        "output": "您好！您可以在 App 首页点击「我的」→「会员中心」查看当前的会员等级、成长值和专属权益。不同等级享有不同的折扣力度、免邮次数和专属客服服务。成长值每日更新，持续消费和完成任务可以提升等级。"
    },
]


def format_chatglm3(sample: dict) -> dict:
    """将单条数据格式化为 ChatGLM3 对话格式"""
    conversation = [
        {"role": "system", "content": sample["instruction"]},
        {"role": "user", "content": sample["input"]},
        {"role": "assistant", "content": sample["output"]},
    ]

    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME, trust_remote_code=config.TRUST_REMOTE_CODE
    )

    formatted = tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=False
    )

    return {"text": formatted}


def prepare_dataset(
    data_path: Optional[str] = None,
    use_sample: bool = True,
) -> DatasetDict:
    """
    准备数据集

    Args:
        data_path: JSON/JSONL 数据集路径（可选）
        use_sample: 无外部数据时使用内置示例

    Returns:
        DatasetDict {train, validation}
    """
    if data_path and Path(data_path).exists():
        with open(data_path, "r", encoding="utf-8") as f:
            raw = json.load(f) if data_path.endswith(".json") else [json.loads(l) for l in f if l.strip()]
        logger.info(f"加载外部数据集：{len(raw)} 条")
    elif use_sample:
        raw = SAMPLE_DATA
        logger.info(f"使用内置示例数据：{len(raw)} 条")
    else:
        raise ValueError("无可用数据：请提供 data_path 或设置 use_sample=True")

    dataset = Dataset.from_list(raw)
    dataset = dataset.map(format_chatglm3, remove_columns=dataset.column_names)

    # 90% 训练 / 10% 验证
    split = dataset.train_test_split(test_size=0.1, seed=42)

    result = DatasetDict({
        "train": split["train"],
        "validation": split["test"],
    })

    logger.info(f"数据集准备完成：训练集 {len(result['train'])} 条 | 验证集 {len(result['validation'])} 条")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ds = prepare_dataset()
    print(f"训练样本数: {len(ds['train'])}")
    print(f"样例:\n{ds['train'][0]['text'][:500]}...")
