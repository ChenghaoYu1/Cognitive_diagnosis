"""
批量生成 24 道同时考查"评价"和"创造"能力的高中物理题
=====================================================

生成规则:
  1. 知识点轮换列表（共24道，编号001-024）
  2. 命题类型与知识点匹配
  3. 调用 LLM 异步生成，temperature=0.5，max_tokens=2000
  4. 校验 evaluation/creation 置信度 >= 0.6
  5. 追加到 items_86.jsonl，保存为 items_110.jsonl

输出:
  data/raw/items_110.jsonl（新题库，110道题）
"""

import asyncio
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm.llm_client import LLMClient, AsyncLLMBatchGenerator


KNOWLEDGE_ORDER = [
    "v2-x图像", "函数关系", "自由落体", "图像比较",
    "a-x图像", "极值问题", "避碰问题", "图像分析",
    "相遇问题", "接力棒问题", "临界问题",
    "v2-x图像", "函数关系", "自由落体", "图像比较",
    "a-x图像", "极值问题", "避碰问题", "图像分析",
    "相遇问题", "接力棒问题", "临界问题",
    "v2-x图像", "自由落体"
]

TYPE_B_TOPICS = {"v2-x图像", "函数关系", "极值问题"}
TYPE_A_TOPICS = {"自由落体"}
TYPE_C_TOPICS = {"图像比较", "图像分析", "a-x图像"}
TYPE_D_TOPICS = {"避碰问题", "临界问题"}
TYPE_E_TOPICS = {"相遇问题", "接力棒问题"}

TYPE_DESCRIPTIONS = {
    "A": """类型A：实验设计+误差评判
题目要求学生设计一个全新的实验方案（非课本标准方案），并对方案的误差来源、适用条件进行评判。
示例：设计测量当地重力加速度的新方案，比较不同方法的误差大小。""",

    "B": """类型B：解法提出+优劣评价
题目要求学生提出一种原创的解题方法（非课堂讲授的标准方法），并比较不同方法的优劣。
示例：用能量法和动力学法分别求解，判断哪种方法更简捷。""",

    "C": """类型C：模型构建+合理性论证
题目要求学生构建一个新的物理模型解决非常规问题，并论证模型的合理性和适用范围。
示例：构建等效模型简化复杂运动，说明模型在什么条件下成立。""",

    "D": """类型D：临界问题+方案设计
题目涉及临界状态分析，要求学生设计方案避免或利用临界条件，并评价方案的可行性。
示例：设计避碰方案，判断不同方案的适用条件。""",

    "E": """类型E：相遇/接力+策略优化
题目涉及相遇或接力问题，要求学生设计最优策略，并评价不同策略的优劣。
示例：设计接力交接方案，比较不同策略的成功率。"""
}


def get_question_type(knowledge_tag: str) -> str:
    """根据知识点返回命题类型"""
    if knowledge_tag in TYPE_A_TOPICS:
        return "A"
    elif knowledge_tag in TYPE_B_TOPICS:
        return "B"
    elif knowledge_tag in TYPE_C_TOPICS:
        return "C"
    elif knowledge_tag in TYPE_D_TOPICS:
        return "D"
    elif knowledge_tag in TYPE_E_TOPICS:
        return "E"
    else:
        return "B"


def build_prompt(knowledge_tag: str, index: int) -> str:
    """构建生成题目用的 Prompt"""
    q_type = get_question_type(knowledge_tag)
    type_desc = TYPE_DESCRIPTIONS[q_type]
    num_str = f"{index:03d}"

    prompt = f"""你是一位高中物理命题专家。请命制一道同时考查"评价"和"创造"能力的高中物理题。

【核心要求】
这道题必须同时满足以下两个条件：

创造：学生必须提出一个新的、课本上没有现成答案的方案、方法或模型。

评价：学生必须对自己的方案进行评判，如分析优劣、说明适用条件、预测可能的误差或局限。

【布鲁姆定义（严格版）】

创造(creation)：设计全新的实验方案、提出原创的解题思路（非教材/课堂讲授的标准方法）、构建新的物理模型解决非常规问题。
⛔ 不属于创造：课本上已有的标准实验方案；课堂讲授过的标准解题方法；选择已有的多种方法组合。

评价(evaluation)：比较不同解题方法的优劣、判断计算结果的物理合理性、评估物理模型的适用范围、识别题目中的陷阱、对实验误差进行排序或评判严重程度。
⛔ 不属于评价：单纯的误差列举；单纯的条件区分；没有评判标准的"你觉得哪个更好"。

【命题类型】
{type_desc}

【当前需要命制的知识点】
{knowledge_tag}

【输出格式】
严格输出一个 JSON 对象，不要附加任何其他文字：
{{
"id": "item_eval_create_{num_str}",
"stem": "题干文本（含 LaTeX 公式）",
"answer": "参考答案（需包含方案描述+评价判断）",
"explanation": "简明解析",
"difficulty": "hard",
"knowledge_tag": "{knowledge_tag}",
"source_type": "self_generated",
"source_origin": "LLM定向生成-评价+创造",
"attributes": {{
"memory": 0.0,
"comprehension": 0.0,
"application": 0.0,
"analysis": 0.0,
"evaluation": 0.7,
"creation": 0.7
}},
"evidence_fragments": ["支持评价和创造属性判断的关键词句1", "关键词句2"]
}}

【核心要求】

"评价"和"创造"属性的置信度均应不低于 0.6。

题目必须紧密围绕指定知识点。

难度为 hard。

必须是开放性的，不能有唯一标准答案。

题干中要包含必要的物理情境和数据，但不要过于复杂。

LaTeX 公式使用 $...$ 包裹。"""

    return prompt


def validate_item(item: Dict[str, Any], knowledge_tag: str, index: int) -> Tuple[bool, str]:
    """校验生成的题目

    返回:
        (is_valid, error_msg)
    """
    if item is None:
        return False, "返回结果为 None"

    required_fields = ['id', 'stem', 'answer', 'explanation', 'difficulty',
                       'knowledge_tag', 'source_type', 'source_origin',
                       'attributes', 'evidence_fragments']

    for field in required_fields:
        if field not in item:
            return False, f"缺少字段: {field}"

    attrs = item.get('attributes', {})
    eval_score = attrs.get('evaluation', 0.0)
    crea_score = attrs.get('creation', 0.0)

    if eval_score < 0.6:
        return False, f"evaluation 置信度 {eval_score} < 0.6"
    if crea_score < 0.6:
        return False, f"creation 置信度 {crea_score} < 0.6"

    expected_id = f"item_eval_create_{index:03d}"
    if item.get('id') != expected_id:
        return False, f"ID 不匹配: 期望 {expected_id}, 实际 {item.get('id')}"

    if item.get('difficulty') != 'hard':
        return False, f"难度应为 hard，实际为 {item.get('difficulty')}"

    return True, ""


def load_existing_items() -> List[Dict[str, Any]]:
    """加载现有题库"""
    items_path = PROJECT_ROOT / 'data' / 'raw' / 'items_86.jsonl'
    items = []
    with open(items_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def save_items(items: List[Dict[str, Any]], output_path: Path) -> None:
    """保存题库到 JSONL 文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


async def generate_items(
    client: LLMClient,
    max_concurrency: int = 5,
    max_retries: int = 2,
    min_eval_score: float = 0.6,
    min_crea_score: float = 0.6,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """异步生成 24 道题目

    返回:
        (success_items, failed_items)
    """
    generator = AsyncLLMBatchGenerator(
        client, max_concurrency=max_concurrency, max_retries=max_retries
    )

    prompts = [build_prompt(tag, idx + 1) for idx, tag in enumerate(KNOWLEDGE_ORDER)]

    print(f"\n开始生成 {len(prompts)} 道题目...")
    print(f"  并发数: {max_concurrency}")
    print(f"  最大重试: {max_retries}")
    print()

    results = await generator.generate_batch(prompts, temperature=0.5, max_tokens=2000)

    success_items = []
    failed_items = []

    for idx, result, error in results:
        knowledge_tag = KNOWLEDGE_ORDER[idx]
        expected_id = f"item_eval_create_{idx + 1:03d}"

        if error:
            print(f"  [{idx + 1:02d}] {knowledge_tag:10s} — 生成失败: {error}")
            failed_items.append({
                'index': idx + 1,
                'knowledge_tag': knowledge_tag,
                'error': error,
            })
            continue

        is_valid, msg = validate_item(result, knowledge_tag, idx + 1)
        if is_valid:
            print(f"  [{idx + 1:02d}] {knowledge_tag:10s} -- OK")
            success_items.append(result)
        else:
            print(f"  [{idx + 1:02d}] {knowledge_tag:10s} — 校验失败: {msg}")
            failed_items.append({
                'index': idx + 1,
                'knowledge_tag': knowledge_tag,
                'error': msg,
                'partial_result': result,
            })

    return success_items, failed_items


def print_statistics(
    success_items: List[Dict[str, Any]],
    failed_items: List[Dict[str, Any]],
    existing_items: List[Dict[str, Any]],
) -> None:
    """打印统计信息"""
    print("\n" + "=" * 60)
    print("  生成统计")
    print("=" * 60)
    print(f"\n  成功生成: {len(success_items)} 道")
    print(f"  生成失败: {len(failed_items)} 道")

    if success_items:
        print("\n  新增题目 knowledge_tag 分布:")
        tag_counts = Counter(item['knowledge_tag'] for item in success_items)
        for tag, count in sorted(tag_counts.items()):
            print(f"    {tag}: {count}")

    print(f"\n  原题库: {len(existing_items)} 道")
    print(f"  新题库: {len(existing_items) + len(success_items)} 道")

    if failed_items:
        print("\n  失败列表:")
        for fail in failed_items:
            print(f"    [{fail['index']:02d}] {fail['knowledge_tag']}: {fail['error']}")


def print_next_steps() -> None:
    """打印后续步骤提示"""
    print("\n" + "=" * 60)
    print("  后续步骤")
    print("=" * 60)
    print("""
  1. 新题库已保存为 data/raw/items_110.jsonl

  2. 需重新运行以下脚本:
     - q_matrix/builder.py        （重新生成 Q 矩阵）
     - simulation/mirt_params.py   （重新生成 IRT 参数）
     - simulation/response_generator.py  （重新生成作答数据）

  3. 然后重训模型，重跑实验:
     - experiments/train_all_models.py
     - experiments/cold_start.py
     - experiments/noise_robustness.py

  4. 注意更新以下文件中的题数引用:
     - utils/data_loader.py: 'irt_responses_86.csv' → 'irt_responses_110.csv'
     - simulation/response_generator.py: 注释中的 86 → 110
     - outputs/q_matrix_86.npy → outputs/q_matrix_110.npy
     - outputs/q_soft_weights_86.npy → outputs/q_soft_weights_110.npy
""")


async def main():
    """主流程"""
    print("=" * 60)
    print("  批量生成评价+创造能力物理题")
    print("=" * 60)

    client = LLMClient()

    existing_items = load_existing_items()
    print(f"\n  已加载原题库: {len(existing_items)} 道")

    success_items, failed_items = await generate_items(
        client,
        max_concurrency=5,
        max_retries=2,
    )

    if success_items:
        new_items = existing_items + success_items
        output_path = PROJECT_ROOT / 'data' / 'raw' / 'items_110.jsonl'
        save_items(new_items, output_path)
        print(f"\n  已保存新题库 → {output_path}")

    print_statistics(success_items, failed_items, existing_items)
    print_next_steps()


if __name__ == '__main__':
    asyncio.run(main())
