"""
LLM-统计一致性对齐检验
=======================
比较 LLM 软权重与 CDM 参数/数据实际效果之间的一致性，
标注分歧较大的题目，输出校验报告。
核心逻辑:
  - 对每道题 j、每个属性 k，对比
      LLM 软权重 c_jk  vs  掌握/未掌握该属性的学生在该题上的正确率差异
  - 如果 c_jk=1.0 但差异很小 → LLM 高估了该属性的作用
  - 如果 c_jk=0    但差异很大 → LLM 遗漏了该属性的影响
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
ATTR_LABELS = ['记忆', '理解', '应用', '分析', '评价', '创造']


def load_data():
    R = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in R.columns if c != 'student_id']
    R_mat = R[item_ids].values
    true_mastery = pd.read_csv(
        PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv'
    )[ATTR_NAMES].values
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy')
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy')
    return R_mat, item_ids, true_mastery, Q_soft, Q


def load_model_mastery(model_name: str) -> np.ndarray:
    name_map = {
        'dina': 'dina', 'gdina': 'gdina', 'wdina': 'wdina',
        'neuralcdm': 'neuralcdm', 'conf_neuralcdm': 'conf_neuralcdm',
    }
    path = PROJECT_ROOT / 'outputs' / f'{name_map[model_name]}_mastery_prob.csv'
    df = pd.read_csv(path)
    return (df[ATTR_NAMES].values >= 0.5).astype(int)


def compute_attr_effect(R: np.ndarray, mastery_bin: np.ndarray,
                        Q_soft: np.ndarray) -> pd.DataFrame:
    """对每道题计算每个属性的"掌握-未掌握正确率差异"

    返回 DataFrame，每行 = 一道题 × 一个属性
    """
    N, J = R.shape
    K = mastery_bin.shape[1]
    rows = []

    for j in range(J):
        for k in range(K):
            c_jk = Q_soft[j, k]
            mastered = mastery_bin[:, k] == 1
            not_mastered = ~mastered

            if mastered.sum() < 3 or not_mastered.sum() < 3:
                effect = float('nan')
            else:
                p_m = R[mastered, j].mean()
                p_nm = R[not_mastered, j].mean()
                effect = p_m - p_nm

            rows.append({
                'item_id': j,
                'attribute': ATTR_NAMES[k],
                'n_mastered': int(mastered.sum()),
                'n_not_mastered': int(not_mastered.sum()),
                'p_correct_mastered': round(p_m, 4) if not np.isnan(effect) else float('nan'),
                'p_correct_not_mastered': round(p_nm, 4) if not np.isnan(effect) else float('nan'),
                'effect_size': round(effect, 4) if not np.isnan(effect) else float('nan'),
                'llm_weight': c_jk,
            })

    return pd.DataFrame(rows)


def flag_discrepancies(df: pd.DataFrame) -> pd.DataFrame:
    """标注 LLM 权重与实际效果之间的偏离

    - 高估 (overestimated): llm_weight >= 0.67 且 effect_size < 0.05
    - 遗漏 (missed):        llm_weight <= 0.33 且 effect_size > 0.15
    """
    flags = []
    for _, row in df.iterrows():
        effect = row['effect_size']
        if np.isnan(effect):
            flags.append('insufficient_data')
        elif row['llm_weight'] >= 0.67 and effect < 0.05:
            flags.append('overestimated')
        elif row['llm_weight'] <= 0.33 and effect > 0.15:
            flags.append('missed')
        else:
            flags.append('ok')
    df['flag'] = flags
    return df


def compute_alignment_metrics(df: pd.DataFrame) -> dict:
    """计算整体对齐指标"""
    valid = df.dropna(subset=['effect_size'])
    n_total = len(valid)
    n_over = (valid['flag'] == 'overestimated').sum()
    n_miss = (valid['flag'] == 'missed').sum()
    n_ok = (valid['flag'] == 'ok').sum()

    # Spearman 相关：LLM 权重 vs 实际效果
    from scipy.stats import spearmanr
    rho, pval = spearmanr(valid['llm_weight'], valid['effect_size'])

    return {
        'n_total': n_total,
        'n_ok': n_ok,
        'n_overestimated': n_over,
        'n_missed': n_miss,
        'ok_rate': n_ok / n_total if n_total > 0 else 0,
        'spearman_rho': round(rho, 4),
        'spearman_p': round(pval, 6),
    }


def main():
    print("=" * 55)
    print("  LLM-统计一致性对齐检验")
    print("=" * 55)

    R, item_ids, true_mastery, Q_soft, Q = load_data()
    J, K = Q_soft.shape
    print(f"  题目: {J}, 属性: {K}")

    # 用真实掌握计算基准效果（ground truth）
    print("\n  基于真实掌握向量的属性效果（理论基准）...")
    df_true = compute_attr_effect(R, true_mastery, Q_soft)
    df_true = flag_discrepancies(df_true)

    # 用各模型推断的掌握计算效果
    model_results = {}
    for name in ['dina', 'gdina', 'wdina', 'neuralcdm', 'conf_neuralcdm']:
        print(f"\n  基于 {name} 推断掌握...")
        mastery = load_model_mastery(name)
        df = compute_attr_effect(R, mastery, Q_soft)
        df = flag_discrepancies(df)
        model_results[name] = df

    # ── 整体统计 ──
    print("\n" + "=" * 80)
    print("  整体对齐指标")
    print("=" * 80)
    header = f"{'数据来源':<18s}  {'一致率':<8s}  {'高估':<8s}  {'遗漏':<8s}  {'Spearman ρ':<10s}"
    print(header)
    print("-" * 80)

    for src_name, df in [('真实掌握(基准)', df_true)] + list(model_results.items()):
        m = compute_alignment_metrics(df)
        print(f"  {src_name:<18s}  {m['ok_rate']:<8.2%}  {m['n_overestimated']:<8d}  "
              f"{m['n_missed']:<8d}  {m['spearman_rho']:<10.4f}")

    # ── 高分歧题目明细 ──
    print("\n" + "=" * 80)
    print("  高分歧题目明细（以 wDINA 推断为基准）")
    print("=" * 80)
    df_w = model_results['wdina']
    flagged = df_w[df_w['flag'].isin(['overestimated', 'missed'])]
    if len(flagged) > 0:
        print(f"  {'题目':<6s}  {'属性':<14s}  {'LLM权重':<8s}  {'实际效果':<10s}  {'标注':<14s}")
        print("-" * 80)
        for _, row in flagged.iterrows():
            print(f"  item_{int(row['item_id']):<4d}  {row['attribute']:<14s}  "
                  f"{row['llm_weight']:<8.2f}  {row['effect_size']:<10.4f}  {row['flag']:<14s}")
    else:
        print("  (无分歧题目)")

    # ── Conf-NeuralCDM weight_transform 检查 ──
    print("\n" + "=" * 80)
    print("  Conf-NeuralCDM weight_transform 偏离度")
    print("=" * 80)
    try:
        import torch
        model_path = PROJECT_ROOT / 'outputs' / 'conf_neuralcdm_best.pth'
        state = torch.load(model_path, map_location='cpu', weights_only=True)
        W = state.get('weight_transform.weight', state.get('weight_transform.weight', None))
        if W is not None:
            W_np = W.numpy()
            diff = np.abs(W_np - np.eye(K))
            print(f"  平均绝对偏离: {diff.mean():.4f}")
            print(f"  最大偏离:      {diff.max():.4f}")
            print(f"\n  weight_transform 矩阵:")
            for i in range(K):
                row_str = '  '.join(f'{W_np[i, j]:.4f}' for j in range(K))
                print(f"    {ATTR_LABELS[i]}: [{row_str}]")
    except Exception as e:
        print(f"  (无法加载模型: {e})")

    # ── 单题案例 ──
    print("\n" + "=" * 80)
    print("  单题对齐案例（LLM 权重 vs 真实效果）")
    print("=" * 80)
    df_true_sorted = df_true.sort_values('effect_size', ascending=False)
    print("\n  效果最强的 5 个（题×属性）:")
    print(f"  {'题目':<6s}  {'属性':<14s}  {'LLM权重':<8s}  {'真实效果':<10s}  {'一致':<6s}")
    for _, row in df_true_sorted.head(5).iterrows():
        ok = '[OK]' if row['flag'] == 'ok' else '[MISMATCH]'
        print(f"  item_{int(row['item_id']):<4d}  {row['attribute']:<14s}  "
              f"{row['llm_weight']:<8.2f}  {row['effect_size']:<10.4f}  {ok}")

    print("\n  效果最弱的 5 个（题×属性）:")
    df_true_sorted_asc = df_true.sort_values('effect_size', ascending=True)
    for _, row in df_true_sorted_asc.head(5).iterrows():
        ok = '[OK]' if row['flag'] == 'ok' else '[MISMATCH]'
        print(f"  item_{int(row['item_id']):<4d}  {row['attribute']:<14s}  "
              f"{row['llm_weight']:<8.2f}  {row['effect_size']:<10.4f}  {ok}")

    print("\n对齐检验完成")


if __name__ == '__main__':
    main()
