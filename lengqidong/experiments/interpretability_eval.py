"""
可解释性评估 — LLM 驱动 Q 矩阵认知可解释性量化
=============================================

量化指标:

  1. 属性单调性 (Attribute Monotonicity)
     对每个属性，按掌握概率分箱后排序 vs 正确率的 Kendall's τ
     τ > 0.3 可接受，τ > 0.5 良好

  2. 效应量一致性 (Effect Size Consistency)
     LLM 软权重 vs 真实掌握效应量的 Spearman ρ

"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
ATTR_LABELS = ['记忆', '理解', '应用', '分析', '评价', '创造']


def load_data():
    R = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_cols = [c for c in R.columns if c != 'student_id']
    R_mat = R[item_cols].values

    true_mastery = pd.read_csv(
        PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv'
    )[ATTR_NAMES].values

    Q_hard = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy')
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy')

    mastery_probs = {}
    for name in ['dina', 'gdina', 'wdina', 'neuralcdm', 'conf_neuralcdm']:
        path = PROJECT_ROOT / 'outputs' / f'{name}_mastery_prob.csv'
        if path.exists():
            df = pd.read_csv(path)
            mastery_probs[name] = df[ATTR_NAMES].values

    return R_mat, item_cols, true_mastery, Q_hard, Q_soft, mastery_probs


def compute_monotonicity(mastery_prob: np.ndarray, R: np.ndarray,
                         Q_soft: np.ndarray, n_bins: int = 5) -> dict:
    """对每个属性算单调性：掌握概率排序 → 分箱后排序 vs 正确率的 Kendall's τ."""
    N, K = mastery_prob.shape
    results = {}

    for k in range(K):
        prob = mastery_prob[:, k]

        # 该属性相关的题目
        rel_items = np.where(Q_soft[:, k] > 0)[0]
        if len(rel_items) == 0:
            rel_items = np.arange(R.shape[1])

        order = np.argsort(prob)
        ordered_responses = R[order][:, rel_items]

        bin_size = N // n_bins
        bin_accs = []
        for b in range(n_bins):
            start = b * bin_size
            end = start + bin_size if b < n_bins - 1 else N
            bin_accs.append(float(ordered_responses[start:end].mean()))

        tau, p = kendalltau(range(n_bins), bin_accs)
        results[ATTR_NAMES[k]] = {
            'tau': round(tau, 4),
            'p_value': round(p, 6),
            'bin_accs': [round(x, 4) for x in bin_accs],
        }

    return results


def main():
    print("=" * 60)
    print("  可解释性评估")
    print("  LLM 驱动 Q 矩阵认知可解释性量化")
    print("=" * 60)

    R, item_ids, true_mastery, Q_hard, Q_soft, mastery_probs = load_data()
    print(f"\n  学生: {R.shape[0]}, 题目: {R.shape[1]}, 属性: {6}")

    # —— 1. 属性单调性 ——
    print("\n" + "=" * 60)
    print("  1. 属性单调性 (Kendall's τ)")
    print("  " + "-" * 56)

    all_results = []
    model_list = [('true_mastery', '真实掌握(基准)'), ('dina', 'DINA'), ('gdina', 'G-DINA'),
                  ('wdina', 'wDINA'), ('neuralcdm', 'NeuralCDM'), ('conf_neuralcdm', 'Conf-NeuralCDM')]
    for model_name, model_label in model_list:
        if model_name != 'true_mastery' and model_name not in mastery_probs:
            continue
        prob = true_mastery if model_name == 'true_mastery' else mastery_probs[model_name]
        results = compute_monotonicity(prob, R, Q_soft if model_name == 'true_mastery' else Q_soft)
        all_results.append((model_label, results, model_name))

        print(f"\n  [{model_label}]")
        for k_idx, attr in enumerate(ATTR_NAMES):
            r = results[attr]
            if r['p_value'] < 0.05:
                flag = "[OK]" if r['tau'] > 0.3 else ("[WARN]" if r['tau'] > 0 else "[NG]")
            else:
                flag = "[NG](p>0.05)"
            print(f"    {attr:<14s}  τ={r['tau']:<8.4f}  p={r['p_value']:<8.6f}  {flag}")

    # —— 2. 汇总 ——
    print("\n" + "=" * 60)
    print("  汇总")
    print("  " + "-" * 56)
    print(f"\n  {'模型':<22s}  {'平均τ':<8s}  {'τ>0.3比例':<10s}  {'评价':<10s}")
    print("  " + "-" * 50)

    for label, results, _ in all_results:
        taus = [results[a]['tau'] for a in ATTR_NAMES]
        mean_tau = float(np.mean(taus))
        ok_ratio = float(np.mean([t > 0.3 for t in taus]))
        note = "优良" if mean_tau > 0.4 else ("合格" if mean_tau > 0.15 else "差")
        print(f"  {label:<22s}  {mean_tau:<8.4f}  {ok_ratio:<10.2%}  {note:<10s}")

    # —— 3. 效应量一致性（复用 alignment_check） ——
    print("\n" + "=" * 60)
    print("  2. 效应量一致性 (LLM 权重 vs 真实效应)")
    print("  " + "-" * 56)
    try:
        from experiments.alignment_check import (
            compute_attr_effect, flag_discrepancies, compute_alignment_metrics
        )
        df_true = compute_attr_effect(R, true_mastery, Q_soft)
        df_true = flag_discrepancies(df_true)
        metrics = compute_alignment_metrics(df_true)
        print(f"\n  Spearman ρ = {metrics['spearman_rho']}  (p={metrics['spearman_p']})")
        print(f"  一致率     = {metrics['ok_rate']:.2%}")
        print(f"  高估       = {metrics['n_overestimated']} 处")
        print(f"  遗漏       = {metrics['n_missed']} 处")
    except Exception as e:
        print(f"  (跳过: {e})")
        metrics = {}

    # —— 保存 ——
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    serializable = {
        'monotonicity': {
            label: {a: {k: v for k, v in r.items() if k != 'bin_accs'}
                    for a, r in results.items()}
            for label, results, _ in all_results
        },
        'effect_consistency': metrics,
    }
    out_path = PROJECT_ROOT / 'outputs' / 'interpretability_results.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)
    print(f"\n  已保存 → {out_path}")

    print("\n" + "=" * 60)
    print("  评估完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
