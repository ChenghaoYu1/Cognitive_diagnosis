"""
软权重自动修正脚本
==================
根据 alignment check 结果，对 LLM 标注中的系统性偏差自动修正软权重。

修正逻辑:
  1. 遗漏 (missed): weight <= 0.33 但 effect > 0.15 → 线性映射到 [0.33, 1.0]
  2. 高估 (overestimated): weight >= 0.67 但 effect < 0.05 → 降至 0.33

用法:
  python experiments/fix_soft_weights.py                    # 仅报告，不修改
  python experiments/fix_soft_weights.py --apply            # 修正并保存
  python experiments/fix_soft_weights.py --apply --overwrite  # 修正并覆盖原文件

输出:
  outputs/q_soft_weights_fixed.npy   — 修正后的软权重矩阵 (--apply 时)
"""

import argparse
import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.alignment_check import (
    load_data, compute_attr_effect, flag_discrepancies,
    ATTR_NAMES
)


def apply_fix(Q_soft: np.ndarray,
              effect_df) -> np.ndarray:
    """根据真实掌握的效果量修正 LLM 软权重

    处理两种偏差:
      - missed (低估): weight <= 0.33, effect > 0.15 → 上调
      - overestimated (高估): weight >= 0.67, effect < 0.05 → 下调

    返回:
        Q_fixed — (J, K) 修正后的软权重
    """
    Q_fixed = Q_soft.copy()
    fix_log = []

    for _, row in effect_df.iterrows():
        if np.isnan(row['effect_size']):
            continue

        j = int(row['item_id'])
        k = ATTR_NAMES.index(row['attribute'])
        flag = row['flag']
        effect = row['effect_size']
        old_val = Q_fixed[j, k]

        if flag == 'missed':
            # effect_size ∈ [0.15, 0.80] → weight ∈ [0.33, 1.0]
            clipped = np.clip(effect, 0.15, 0.80)
            new_val = 0.33 + (clipped - 0.15) / (0.80 - 0.15) * (1.0 - 0.33)
            new_val = float(np.clip(new_val, 0.33, 1.0))
            new_val = round(new_val * 100) / 100

        elif flag == 'overestimated' and old_val >= 0.67:
            # 高估: 降至 0.33
            new_val = 0.33

        else:
            continue

        Q_fixed[j, k] = new_val
        fix_log.append((j, k, row['attribute'], old_val, new_val, effect, flag))

    return Q_fixed, fix_log


def print_report(fix_log, Q_soft, Q_fixed):
    """打印修正报告"""
    print("  " + "-" * 60)
    print(f"  {'题号':<6s}  {'属性':<14s}  {'原值':<6s}  {'新值':<6s}  {'效果量':<8s}  {'类型':<12s}")
    print("  " + "-" * 60)
    for j, k, attr, old, new, effect, flag in fix_log:
        print(f"  item_{j:<3d}  {attr:<14s}  {old:<6.2f}  {new:<6.2f}  {effect:<8.4f}  {flag:<12s}")
    print("  " + "-" * 60)
    print(f"  共修正 {len(fix_log)} 处")
    print()

    diff = Q_fixed - Q_soft
    print(f"  变化统计:")
    print(f"    原始软权重取值: {sorted(set(Q_soft.flatten().round(2)))}")
    print(f"    修正后取值:     {sorted(set(Q_fixed.flatten().round(2)))}")
    print(f"    均值变化: {diff.mean():.4f}")
    print(f"    最大增幅: {diff.max():.4f}")
    print(f"    最大降幅: {diff.min():.4f}")
    print(f"    不变比例: {(diff == 0).mean():.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="软权重自动修正脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--apply", action="store_true",
                        help="执行修正并保存到 q_soft_weights_fixed.npy")
    parser.add_argument("--overwrite", action="store_true",
                        help="修正后直接覆盖原文件 q_soft_weights.npy（需配合 --apply）")
    args = parser.parse_args()

    print("=" * 55)
    print("  软权重自动修正")
    print("=" * 55)

    if not args.apply:
        print("  [预览模式] 使用 --apply 执行修正")

    # 加载数据
    R, item_ids, true_mastery, Q_soft, Q = load_data()
    J, K = Q_soft.shape
    print(f"  题目: {J}, 属性: {K}")

    # 用真实掌握算效果量
    print("\n  计算真实掌握效果量...")
    df = compute_attr_effect(R, true_mastery, Q_soft)
    df = flag_discrepancies(df)
    n_missed = (df['flag'] == 'missed').sum()
    n_over = (df['flag'] == 'overestimated').sum()
    print(f"  遗漏 (missed):        {n_missed} 处")
    print(f"  高估 (overestimated): {n_over} 处")

    # 执行修正
    Q_fixed, fix_log = apply_fix(Q_soft, df)

    # 打印报告
    print(f"\n  修正明细:")
    print_report(fix_log, Q_soft, Q_fixed)

    if args.apply:
        # 备份原文件
        orig_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy'
        backup_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_orig.npy'
        if args.overwrite:
            if not backup_path.exists():
                import shutil
                shutil.copy2(orig_path, backup_path)
                print(f"\n  已备份原文件 → q_soft_weights_orig.npy")

        # 保存修正文件
        if args.overwrite:
            out_path = orig_path
        else:
            out_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_fixed.npy'
        np.save(out_path, Q_fixed)
        print(f"  已保存修正后软权重 → {out_path}")

    else:
        print(f"\n  使用 --apply 执行修正并保存")
        print(f"  使用 --apply --overwrite 覆盖原文件（自动备份）")


if __name__ == '__main__':
    main()
