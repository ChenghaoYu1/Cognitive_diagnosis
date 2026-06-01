"""1
题目数据预处理模块
===================
输入:   lengqidong/exercises.json          （原始题库，含题干/答案/难度/标签等）
        lengqidong/legacy/exercises.irt.json  （IRT参数，含a/b/c）
输出:   lengqidong/data/raw/items_110.jsonl   （标准化JSONL，每行一条题目）

功能:   1. 读取并匹配两个输入文件（以irt.json的id为基准）
        2. 清洗题干（去除题源前缀）
        3. 字段映射与转换（难度映射、标签拼接等）
        4. 输出标准JSONL格式
        5. 打印统计信息
"""

import json
import re
import sys
from pathlib import Path
from collections import Counter


def get_project_root() -> Path:
    """获取项目根目录（lengqidong/）"""
    return Path(__file__).resolve().parent.parent


def load_exercises(exercises_path: Path) -> list[dict]:
    """读取 exercises.json，返回题目列表

    输入文件:
        exercises.json — 原始题库，列表格式，每项含 id/content/answer/explanation/difficulty/tags/source 等
    """
    with open(exercises_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"exercises.json 应为列表格式，实际类型为 {type(data)}")
    return data


def load_irt_params(irt_path: Path) -> list[dict]:
    """读取 exercises.irt.json，返回 IRT 参数列表

    输入文件:
        exercises.irt.json — IRT 参数，列表格式，每项含 id/a/b/c
    """
    with open(irt_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"exercises.irt.json 应为列表格式，实际类型为 {type(data)}")
    return data


def clean_stem(content: str) -> str:
    """清洗题干：去除行首的题源信息前缀，保留剩余文字

    规则:
        - 去除形如 '(2025·山东省青岛中学月考)' 的前缀
        - 仅去除最外层括号包裹的题源信息
        - 保留 LaTeX 公式 ($...$) 和 Markdown 标记

    输入:
        content — 原始题干字符串（可能含题源前缀）
    返回:
        清洗后的题干字符串
    """
    # 去除行首的 (题源信息) 前缀，支持中文全角/英文半角括号
    cleaned = re.sub(r'^[\(（][^)）]*[\)）]\s*', '', content)
    return cleaned


def map_difficulty(diff: int | float) -> str:
    """将数值难度映射为文字标签

    规则:
        1 → 'easy'
        2, 3 → 'medium'
        4, 5 → 'hard'

    输入:
        diff — 原始难度数值（1-5）
    返回:
        映射后的难度标签字符串
    """
    if diff == 1:
        return 'easy'
    elif diff in (2, 3):
        return 'medium'
    elif diff in (4, 5):
        return 'hard'
    else:
        print(f"  [警告] 未知难度值: {diff}，默认映射为 medium")
        return 'medium'


def infer_source_type(source: str) -> str:
    """推断题目来源类型

    规则:
        source 为 '原创' 时 → 'self_generated'
        其他情况 → 'real_original'

    输入:
        source — 原始来源字符串
    返回:
        来源类型标签
    """
    if source == '原创':
        return 'self_generated'
    return 'real_original'


def join_tags(tags: list[str]) -> str:
    """将标签数组用中文顿号拼接为字符串

    输入:
        tags — 标签列表，如 ['质点', '位移']
    返回:
        拼接后的字符串，如 '质点、位移'
    """
    if not tags:
        return ''
    return '、'.join(tags)


def build_item(
    exercise: dict,
    irt_params: dict[str, dict]
) -> dict | None:
    """根据一条题目数据和对应的IRT参数，构建标准化的JSONL记录

    输入:
        exercise — exercises.json 中的单条题目
        irt_params — IRT参数字典 { id: {a, b, c} }
    返回:
        标准化后的记录字典；若id不匹配则返回None
    """
    item_id = exercise.get('id', '')
    if item_id not in irt_params:
        return None

    content = exercise.get('content', '')
    stem = clean_stem(content)

    source = exercise.get('source', '')
    source_type = infer_source_type(source)

    difficulty = exercise.get('difficulty', 2)
    difficulty_label = map_difficulty(difficulty)

    tags = exercise.get('tags', [])
    knowledge_tag = join_tags(tags)

    return {
        "id": item_id,
        "stem": stem,
        "answer": exercise.get('answer', ''),
        "explanation": exercise.get('explanation', ''),
        "difficulty": difficulty_label,
        "knowledge_tag": knowledge_tag,
        "source_type": source_type,
        "source_origin": source,
        "attributes": {
            "memory": 0.0,
            "comprehension": 0.0,
            "application": 0.0,
            "analysis": 0.0,
            "evaluation": 0.0,
            "creation": 0.0
        },
        "evidence_fragments": []
    }


def print_statistics(items: list[dict], unmatched_ids: list[str],
                     exercises_path: Path, irt_path: Path) -> None:
    """打印处理统计信息

    输入:
        items — 成功匹配构建的记录列表
        unmatched_ids — 匹配失败的id列表
        exercises_path — 题目文件路径（仅用于显示）
        irt_path — IRT参数文件路径（仅用于显示）
    """
    print(f"=" * 60)
    print(f"题目预处理完成")
    print(f"=" * 60)
    print(f"  输入文件:")
    print(f"    题目: {exercises_path}")
    print(f"    IRT: {irt_path}")
    print(f"  ─────────────────────────────────────────────")
    print(f"  读取题目总数:    {len(items)}")

    # 难度分布
    diff_counter = Counter(item['difficulty'] for item in items)
    print(f"  成功匹配题目数:  {len(items)}")
    print(f"  难度分布:")
    for level in ['easy', 'medium', 'hard']:
        count = diff_counter.get(level, 0)
        bar = '█' * count
        print(f"    {level:8s}: {count:2d}  {bar}")

    # 知识标签覆盖
    print(f"  知识标签覆盖:")
    tag_counter = Counter()
    for item in items:
        tag = item['knowledge_tag']
        if tag:
            for t in tag.split('、'):
                tag_counter[t.strip()] += 1
    for tag, count in sorted(tag_counter.items(), key=lambda x: -x[1]):
        print(f"    {tag:20s}: {count}")

    # 未匹配警告
    if unmatched_ids:
        print(f"  [警告] 匹配失败的 id ({len(unmatched_ids)} 个):")
        for uid in unmatched_ids:
            print(f"    - {uid}")
    else:
        print(f"  [OK] 全部匹配成功，无遗漏")

    print(f"=" * 60)


def main():
    """主流程：加载→匹配→转换→输出→统计"""
    project_root = get_project_root()

    exercises_path = project_root / 'data' / 'raw' / 'exercises_110.json'
    irt_path = project_root / 'data' / 'raw' / 'exercises_irt_110.json'

    output_dir = project_root / 'data' / 'raw'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / 'items_110.jsonl'

    print("正在加载题目数据...")
    exercises = load_exercises(exercises_path)
    print(f"  读取题目: {len(exercises)} 道")

    print("正在加载 IRT 参数...")
    irt_list = load_irt_params(irt_path)
    print(f"  读取 IRT 参数: {len(irt_list)} 条")

    irt_map = {item['id']: item for item in irt_list}

    matched_items = []
    unmatched_ids = []

    for ex in exercises:
        item = build_item(ex, irt_map)
        if item is not None:
            matched_items.append(item)
        else:
            unmatched_ids.append(ex.get('id', ''))

    with open(output_path, 'w', encoding='utf-8') as f:
        for item in matched_items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n已写入 {len(matched_items)} 条记录 → {output_path}")

    print_statistics(matched_items, unmatched_ids, exercises_path, irt_path)


if __name__ == '__main__':
    main()
