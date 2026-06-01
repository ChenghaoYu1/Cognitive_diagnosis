"""4
MIRT 参数生成模块
===================
功能: 将软权重矩阵与原始 IRT 参数结合，生成三维 MIRT 参数

输入:
  lengqidong/data/raw/items_110.jsonl              （题库，获取 item_id 顺序）
  lengqidong/outputs/q_soft_weights_110.npy            （软权重矩阵，110×6）
  lengqidong/legacy/exercises.irt.json             （原始 IRT 参数：a/b/c）

输出:
  lengqidong/data/processed/item_params.csv         （item_id, a1, a2, a3, b, c）

映射流程:
  1. 软权重 → 三维认知重心 (avg1/avg2/avg3)
  2. 按相对权重分配总区分度 a → a1/a2/a3
  3. 裁剪到 [0.1, 2.5]
  4. 难度 b 线性映射到 [-1.5, 1.5]
  5. 猜测 c 保持不变

测试用例:
  输入 soft=[0.33, 0.67, 1.0, 1.0, 0.33, 0.0], a_orig=1.5
  avg1=(0.33+0.67)/2=0.5
  avg2=(1.0+1.0)/2=1.0
  avg3=(0.33+0.0)/2=0.165
  total=1.665
  a1=1.5*(3*0.5/1.665)=1.35
  a2=1.5*(3*1.0/1.665)=2.702→clip→2.5
  a3=1.5*(3*0.165/1.665)=0.446→0.45
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path


# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────
B_ORIG_MIN = 1.0
B_ORIG_MAX = 5.0
B_NEW_MIN = -1.5
B_NEW_MAX = 1.5
A_MIN = 0.1
A_MAX = 2.5

BLOOM_COLS = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']


def get_project_root() -> Path:
    """获取项目根目录（lengqidong/）"""
    return Path(__file__).resolve().parent.parent


# ──────────────────────────────────────────────
# 加载函数
# ──────────────────────────────────────────────


def load_item_ids(jsonl_path: Path) -> list[str]:
    """从 items_110.jsonl 加载 item_id 列表（保持顺序）

    Args:
        jsonl_path — items_110.jsonl 路径
    返回:
        item_id 列表，顺序与 jsonl 行序一致
    """
    ids = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            ids.append(item['id'])
    return ids


def load_original_irt(irt_path: Path) -> dict[str, dict]:
    """加载原始 IRT 参数，返回 { id: {a, b, c} } 映射

    输入:
        irt_path — exercises.irt.json 路径（列表格式，每项含 id/a/b/c）
    返回:
        id → {a, b, c} 的字典
    """
    with open(irt_path, 'r', encoding='utf-8') as f:
        items = json.load(f)

    irt_map = {}
    for item in items:
        irt_map[item['id']] = {
            'a': float(item['a']),
            'b': float(item['b']),
            'c': float(item['c']),
        }
    return irt_map


def load_soft_weights(npy_path: Path) -> np.ndarray:
    """加载软权重矩阵

    输入:
        npy_path — q_soft_weights.npy 路径
    返回:
        shape (N, 6) 的数组，值 ∈ {0, 0.33, 0.67, 1.0}
    """
    return np.load(npy_path)


# ──────────────────────────────────────────────
# 映射函数
# ──────────────────────────────────────────────


def map_to_three_dim(soft_vec: np.ndarray, a_orig: float) -> tuple[float, float, float]:
    """将单题软权重映射为三维区分度 a1/a2/a3

    映射公式:
        avg1 = (c_mem + c_comp) / 2
        avg2 = (c_app + c_ana) / 2
        avg3 = (c_eval + c_creat) / 2
        a_k = a * (3 * avg_k) / (avg1 + avg2 + avg3)
        若和为 0，则 a1 = a2 = a3 = a
        最终裁剪到 [0.1, 2.5]

    参数:
        soft_vec — 长度为 6 的软权重向量
                   [memory, comprehension, application, analysis, evaluation, creation]
        a_orig — 原始总区分度 a

    返回:
        (a1, a2, a3) — 裁剪后的三维区分度
    """
    avg1 = (soft_vec[0] + soft_vec[1]) / 2.0
    avg2 = (soft_vec[2] + soft_vec[3]) / 2.0
    avg3 = (soft_vec[4] + soft_vec[5]) / 2.0

    total = avg1 + avg2 + avg3

    if total == 0:
        a1 = a2 = a3 = a_orig
    else:
        a1 = a_orig * (3.0 * avg1) / total
        a2 = a_orig * (3.0 * avg2) / total
        a3 = a_orig * (3.0 * avg3) / total

    # 裁剪
    a1 = np.clip(a1, A_MIN, A_MAX)
    a2 = np.clip(a2, A_MIN, A_MAX)
    a3 = np.clip(a3, A_MIN, A_MAX)

    return round(a1, 4), round(a2, 4), round(a3, 4)


def calibrate_b(b_original: float,
                b_min: float = B_ORIG_MIN,
                b_max: float = B_ORIG_MAX,
                new_min: float = B_NEW_MIN,
                new_max: float = B_NEW_MAX) -> float:
    """将原始难度 b 线性映射到目标范围

    公式:
        b_new = new_min + (b_original - b_min) / (b_max - b_min) * (new_max - new_min)

    参数:
        b_original — 原始难度值
        b_min — 原始最小难度（1.0）
        b_max — 原始最大难度（5.0）
        new_min — 目标最小值（-1.5）
        new_max — 目标最大值（1.5）

    返回:
        映射后的难度值
    """
    if b_max == b_min:
        return (new_min + new_max) / 2.0
    ratio = (b_original - b_min) / (b_max - b_min)
    b_new = new_min + ratio * (new_max - new_min)
    return round(b_new, 4)


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────


def main():
    """主流程: 加载 → 映射 → 输出 → 统计"""
    project_root = get_project_root()

    jsonl_path = project_root / 'data' / 'raw' / 'items_110.jsonl'
    irt_path = project_root / 'data' / 'raw' / 'exercises_irt_110.json'
    soft_path = project_root / 'outputs' / 'q_soft_weights_110.npy'

    # 解析参数
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--independent', action='store_true',
                        help='独立模式：均分原始区分度，不使用 LLM 软权重')
    args = parser.parse_args()

    # 输出路径
    suffix = '_independent' if args.independent else ''
    output_path = project_root / 'data' / 'processed' / f'item_params{suffix}.csv'

    # 1. 加载数据
    print("正在加载数据...")
    item_ids = load_item_ids(jsonl_path)
    irt_map = load_original_irt(irt_path)
    soft_weights = load_soft_weights(soft_path)

    n_items = len(item_ids)
    print(f"  item_ids: {n_items}")
    print(f"  IRT params: {len(irt_map)}")
    print(f"  soft_weights: {soft_weights.shape}")
    print()

    # 2. 逐题映射
    records = []
    for idx, item_id in enumerate(item_ids):
        if item_id not in irt_map:
            # 新增题目没有IRT参数，使用默认值
            print(f"  [新增] {item_id} 使用默认IRT参数")
            soft = soft_weights[idx]
            # 根据软权重生成区分度
            a_total = 2.0  # 默认总区分度
            a1 = a_total * soft[0] if soft.sum() > 0 else a_total / 3
            a2 = a_total * soft[1] if soft.sum() > 0 else a_total / 3
            a3 = 0.1  # 第三维度通常较小
            # 归一化
            total_a = a1 + a2 + a3
            if total_a > 2.5:
                scale = 2.5 / total_a
                a1 *= scale
                a2 *= scale
                a3 *= scale
            a1 = max(0.1, min(2.5, a1))
            a2 = max(0.1, min(2.5, a2))
            a3 = max(0.1, min(2.5, a3))
            # 难度根据题目属性设置
            b_new = 0.0  # 中等难度
            c = 0.15  # 默认猜测参数
        else:
            irt = irt_map[item_id]

            if args.independent:
                a1 = a2 = a3 = max(irt['a'] / 3.0, 0.1)
            else:
                soft = soft_weights[idx]
                a1, a2, a3 = map_to_three_dim(soft, irt['a'])

            b_new = calibrate_b(irt['b'])
            c = irt['c']

        records.append({
            'item_id': item_id,
            'a1': a1,
            'a2': a2,
            'a3': a3,
            'b': b_new,
            'c': c,
        })

    # 3. 输出 CSV
    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')

    print(f"  已保存: {output_path}  ({len(records)} 行)")
    print()

    # 4. 打印统计
    mode = "（独立模式：均分区分度，无 LLM 信号）" if args.independent else "（含 LLM 软权重）"
    print("=" * 60)
    print(f"  MIRT 参数统计 {mode}")
    print("=" * 60)

    print(f"  成功处理题目数: {len(records)}")

    print(f"\n  三维区分度:")
    for col in ['a1', 'a2', 'a3']:
        vals = df[col]
        print(f"    {col}:  min={vals.min():.4f}  mean={vals.mean():.4f}  max={vals.max():.4f}")

    print(f"\n  难度 b 校准:")
    b_orig_vals = [irt_map[rid]['b'] for rid in item_ids if rid in irt_map]
    b_orig_arr = np.array(b_orig_vals)
    print(f"    校准前: min={b_orig_arr.min()}  max={b_orig_arr.max()}")
    print(f"    校准后: min={df['b'].min():.4f}  max={df['b'].max():.4f}")

    print(f"\n  猜测参数 c:")
    c_vals = df['c']
    print(f"    取值: {sorted(c_vals.unique())}")

    print(f"\n  前 5 题参数预览:")
    print(df.head(5).to_string(index=False))

    print("=" * 60)


if __name__ == '__main__':
    main()
