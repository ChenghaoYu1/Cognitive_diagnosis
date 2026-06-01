"""16
掌握向量恢复评估脚本（优化版）
===============================
直接对比四个诊断模型的二值掌握向量 α' 与真实掌握向量 α_true，
计算每个模型在每个属性上的召回率、精确率、F1。

优化（参考 legacy/ 中 LEVEL_THRESHOLDS 可调阈值思路）:
  - 默认阈值 0.5 对不平衡属性（如 creation 仅 26% 正类）不是最优的
  - 增加阈值校准：为每个模型×属性搜索最优 F1 阈值并对比优化效果

输出:
  outputs/mastery_recovery_detailed.csv     — 细粒度对比（模型×属性）
  outputs/mastery_recovery_summary.csv      — 汇总对比（模型级平均）
  outputs/figures/mastery_recovery_f1.png   — F1 分组柱状图（含优化前后对比）
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
ATTR_LABELS = ['记忆', '理解', '应用', '分析', '评价', '创造']

MODEL_NAMES = ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']


# ──────────────────────────────────────────────
# 数据加载
# ──────────────────────────────────────────────


def load_true_mastery() -> np.ndarray:
    """加载真实掌握向量 (N, K)"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv')
    return df[ATTR_NAMES].values


def load_mastery_prob(model_name: str) -> np.ndarray:
    """加载模型连续掌握概率 (N, K)"""
    name_map = {
        'DINA': 'dina',
        'G-DINA': 'gdina',
        'NeuralCDM': 'neuralcdm',
        'wDINA': 'wdina',
        'Conf-NeuralCDM': 'conf_neuralcdm',
    }
    path = PROJECT_ROOT / 'outputs' / f'{name_map[model_name]}_mastery_prob.csv'
    df = pd.read_csv(path)
    return df[ATTR_NAMES].values


def load_mastery_binary(model_name: str) -> np.ndarray:
    """加载模型二值掌握向量 (N, K)"""
    name_map = {
        'DINA': 'dina',
        'G-DINA': 'gdina',
        'NeuralCDM': 'neuralcdm',
        'wDINA': 'wdina',
        'Conf-NeuralCDM': 'conf_neuralcdm',
    }
    path = PROJECT_ROOT / 'outputs' / f'{name_map[model_name]}_mastery_binary.csv'
    df = pd.read_csv(path)
    return df[ATTR_NAMES].values


# ──────────────────────────────────────────────
# 指标计算
# ──────────────────────────────────────────────


def compute_per_attr_metrics(y_true: np.ndarray,
                              y_pred: np.ndarray) -> dict:
    """
    计算每个属性的召回率、精确率、F1
    """
    results = {}
    for i, attr in enumerate(ATTR_NAMES):
        tp = ((y_pred[:, i] == 1) & (y_true[:, i] == 1)).sum()
        fn = ((y_pred[:, i] == 0) & (y_true[:, i] == 1)).sum()
        fp = ((y_pred[:, i] == 1) & (y_true[:, i] == 0)).sum()

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * recall * precision / (recall + precision)
              if (recall + precision) > 0 else 0.0)

        results[attr] = {
            'recall': round(recall, 4),
            'precision': round(precision, 4),
            'f1': round(f1, 4),
        }
    return results


# ──────────────────────────────────────────────
# 阈值优化：为每个模型×属性搜索最佳 F1 阈值
# ──────────────────────────────────────────────
# 参考 legacy/fit2.py 中 LEVEL_THRESHOLDS = (0.4, 0.7)，
# 固定 0.5 阈值对不平衡属性（如 creation 仅 26%）不是最优的。
# 这里用网格搜索为每个模型×属性找到 F1 最大的阈值。
# ──────────────────────────────────────────────


def find_optimal_thresholds(y_prob: np.ndarray,
                             y_true: np.ndarray) -> dict:
    """
    为每个属性搜索最大化 F1 的最佳阈值

    参数:
        y_prob — (N, K) 连续掌握概率
        y_true — (N, K) 真实掌握

    返回:
        { attr: { 'best_threshold': float, 'metrics': {...} } }
    """
    results = {}
    for i, attr in enumerate(ATTR_NAMES):
        best_f1 = -1.0
        best_th = 0.5
        best_metrics = None

        for th in np.arange(0.05, 0.96, 0.01):
            y_pred = (y_prob[:, i] >= th).astype(int)
            tp = ((y_pred == 1) & (y_true[:, i] == 1)).sum()
            fn = ((y_pred == 0) & (y_true[:, i] == 1)).sum()
            fp = ((y_pred == 1) & (y_true[:, i] == 0)).sum()

            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f1 = (2 * recall * precision / (recall + precision)
                  if (recall + precision) > 0 else 0.0)

            if f1 > best_f1:
                best_f1 = f1
                best_th = th
                best_metrics = {
                    'recall': round(recall, 4),
                    'precision': round(precision, 4),
                    'f1': round(f1, 4),
                }

        results[attr] = {
            'best_threshold': round(best_th, 2),
            'metrics': best_metrics,
        }
    return results


def find_optimal_thresholds_cv(y_prob: np.ndarray,
                                y_true: np.ndarray,
                                n_folds: int = 5) -> dict:
    """
    5折交叉验证搜索最优阈值（无偏 F1 估计）

    每折：在4折上找最优阈值，在1折上评估 F1。
    返回各属性在验证集上的平均 F1 和标准差。

    参数:
        y_prob  — (N, K) 连续掌握概率
        y_true  — (N, K) 真实掌握
        n_folds — 折数

    返回:
        { attr: { 'cv_f1': float, 'cv_f1_std': float, 'avg_threshold': float } }
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    K = y_prob.shape[1]

    # (n_folds, K) 矩阵收集每折验证集 F1 和选出的阈值
    all_f1 = []
    all_th = []

    for train_idx, val_idx in kf.split(y_prob):
        opt = find_optimal_thresholds(y_prob[train_idx], y_true[train_idx])
        ths = np.array([opt[a]['best_threshold'] for a in ATTR_NAMES])
        all_th.append(ths)

        val_pred = (y_prob[val_idx] >= ths[None, :]).astype(int)
        val_metrics = compute_per_attr_metrics(y_true[val_idx], val_pred)
        all_f1.append([val_metrics[a]['f1'] for a in ATTR_NAMES])

    all_f1 = np.array(all_f1)   # (n_folds, K)
    all_th = np.array(all_th)   # (n_folds, K)

    results = {}
    for i, attr in enumerate(ATTR_NAMES):
        results[attr] = {
            'cv_f1': round(float(all_f1[:, i].mean()), 4),
            'cv_f1_std': round(float(all_f1[:, i].std()), 4),
            'avg_threshold': round(float(all_th[:, i].mean()), 2),
        }
    return results


# ──────────────────────────────────────────────
# 绘图
# ──────────────────────────────────────────────


def plot_f1_comparison(default_results: dict,
                        optimized_results: dict,
                        save_path: Path) -> None:
    """
    分组柱状图（优化前后对比）

    每组属性内，左侧是默认阈值 0.5，右侧是最优阈值。
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    colors_default = ['#e74c3c', '#9b59b6', '#3498db', '#2ecc71', '#f39c12']
    colors_opt = ['#c0392b', '#8e44ad', '#2980b9', '#27ae60', '#e67e22']
    markers = ['//', '\\\\', 'xx', '..', 'oo']

    n_groups = len(ATTR_NAMES) + 1  # 6属性 + 平均
    x = np.arange(n_groups)
    width = 0.2  # 一个模型两根柱子并排，跨 0.4；四个模型共占 0.8 宽度
    total_groups = len(MODEL_NAMES)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5),
                              gridspec_kw={'width_ratios': [1, 0.7]})

    # ── 左图：分模型折线图 ──
    ax = axes[0]
    for idx, name in enumerate(MODEL_NAMES):
        f1_default = []
        f1_opt = []
        for attr in ATTR_NAMES:
            f1_default.append(default_results[name][attr]['f1'])
            f1_opt.append(optimized_results[name][attr]['f1'])

        ax.plot(range(len(ATTR_NAMES)), f1_default,
                color=colors_default[idx], marker='o', linestyle='--',
                linewidth=1.5, alpha=0.5, label=f'{name}(默认)')
        ax.plot(range(len(ATTR_NAMES)), f1_opt,
                color=colors_opt[idx], marker='s', linestyle='-',
                linewidth=2, alpha=0.9, label=f'{name}(优化)')

    ax.set_xticks(range(len(ATTR_NAMES)))
    ax.set_xticklabels(ATTR_LABELS, fontsize=10)
    ax.set_ylabel('F1 分数', fontsize=11)
    ax.set_title('各属性 F1 优化前后对比', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7, loc='lower left', ncol=2)
    ax.grid(axis='y', alpha=0.3)

    # ── 右图：分组柱状图 ──
    ax = axes[1]

    for idx, name in enumerate(MODEL_NAMES):
        default_f1s = []
        opt_f1s = []
        for attr in ATTR_NAMES:
            default_f1s.append(default_results[name][attr]['f1'])
            opt_f1s.append(optimized_results[name][attr]['f1'])
        # 加平均
        default_f1s.append(float(np.mean(default_f1s)))
        opt_f1s.append(float(np.mean(opt_f1s)))

        for gi in range(n_groups):
            base_x = gi * (total_groups * width * 2 + 0.15)
            # 默认阈值柱子
            bar_d = ax.bar(base_x + idx * width * 2,
                           default_f1s[gi], width,
                           color=colors_default[idx], alpha=0.4,
                           edgecolor=colors_default[idx], linewidth=0.5)
            # 优化阈值柱子
            bar_o = ax.bar(base_x + idx * width * 2 + width,
                           opt_f1s[gi], width,
                           color=colors_opt[idx], alpha=0.85,
                           edgecolor=colors_opt[idx], linewidth=0.5,
                           hatch=markers[idx])

    # X 轴标签
    tick_positions = []
    for gi in range(n_groups):
        center = gi * (total_groups * width * 2 + 0.15) + (total_groups - 0.5) * width
        tick_positions.append(center)
    group_labels = ATTR_LABELS + ['平均']
    ax.set_xticks(tick_positions)
    ax.set_xticklabels(group_labels, fontsize=10)
    ax.set_ylabel('F1 分数', fontsize=11)
    ax.set_title('各模型 F1 分组柱状图（默认 vs 优化）', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc='gray', alpha=0.3),
               plt.Rectangle((0, 0), 1, 1, fc='gray', alpha=0.85)],
              ['默认阈值 0.5', '最优阈值'], fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存 F1 对比图 → {save_path}")


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────


def main():
    print("=" * 55)
    print("  掌握向量恢复评估（含阈值优化）")
    print("=" * 55)

    y_true = load_true_mastery()
    N = y_true.shape[0]
    K = y_true.shape[1]
    print(f"\n  学生数: {N}, 属性数: {K}")

    # 1. 计算默认阈值 (0.5) 的指标
    print("\n  使用默认阈值 (0.5) ...")
    default_results = {}
    for name in MODEL_NAMES:
        y_pred = load_mastery_binary(name)
        default_results[name] = compute_per_attr_metrics(y_true, y_pred)

    # 2. 搜索最优阈值（in-sample 上界）
    print("\n  搜索每个模型×属性的最优 F1 阈值 ...")
    optimized_results = {}
    threshold_records = {}
    for name in MODEL_NAMES:
        y_prob = load_mastery_prob(name)
        opt = find_optimal_thresholds(y_prob, y_true)
        optimized_results[name] = {attr: opt[attr]['metrics'] for attr in ATTR_NAMES}
        threshold_records[name] = {attr: opt[attr]['best_threshold'] for attr in ATTR_NAMES}
        th_str = '  '.join(f'{threshold_records[name][a]:.2f}' for a in ATTR_NAMES)
        print(f"  {name:<18s}  {th_str}")

    # 2b. 5折 CV 无偏估计
    print("\n  5折交叉验证搜索结果（无偏 F1 估计）...")
    cv_results = {}
    for name in MODEL_NAMES:
        y_prob = load_mastery_prob(name)
        cv = find_optimal_thresholds_cv(y_prob, y_true, n_folds=5)
        cv_results[name] = cv
        cv_str = '  '.join(f'{cv[a]["cv_f1"]:.3f}±{cv[a]["cv_f1_std"]:.3f}' for a in ATTR_NAMES)
        print(f"  {name:<18s}  {cv_str}")

    # 3. 打印对比表（默认 vs 优化 vs CV）
    print()
    print("=" * 180)
    print(f"  {'属性':<8s}  {'DINA':<28s}  {'G-DINA':<28s}  "
          f"{'NeuralCDM':<28s}  {'wDINA':<28s}  {'Conf-NeuralCDM':<28s}")
    print(f"  {'':8s}  {'(默认→优化→CV F1)':<28s}  {'(默认→优化→CV F1)':<28s}  "
          f"{'(默认→优化→CV F1)':<28s}  {'(默认→优化→CV F1)':<28s}  {'(默认→优化→CV F1)':<28s}")
    print("-" * 180)

    for attr in ATTR_NAMES:
        parts = []
        for name in MODEL_NAMES:
            d = default_results[name][attr]
            o = optimized_results[name][attr]
            cv = cv_results[name][attr]
            parts.append(f"{d['f1']:.2f}→{o['f1']:.2f}({cv['cv_f1']:.2f}±{cv['cv_f1_std']:.2f})")
        print(f"  {attr:<8s}  {parts[0]:<28s}  {parts[1]:<28s}  "
              f"{parts[2]:<28s}  {parts[3]:<28s}  {parts[4]:<28s}")
    print("-" * 180)

    # 平均行
    avg_parts = []
    for name in MODEL_NAMES:
        df = float(np.mean([default_results[name][a]['f1'] for a in ATTR_NAMES]))
        of = float(np.mean([optimized_results[name][a]['f1'] for a in ATTR_NAMES]))
        cv_f1 = float(np.mean([cv_results[name][a]['cv_f1'] for a in ATTR_NAMES]))
        cv_std = float(np.mean([cv_results[name][a]['cv_f1_std'] for a in ATTR_NAMES]))
        dr = float(np.mean([default_results[name][a]['recall'] for a in ATTR_NAMES]))
        dp = float(np.mean([default_results[name][a]['precision'] for a in ATTR_NAMES]))
        o_r = float(np.mean([optimized_results[name][a]['recall'] for a in ATTR_NAMES]))
        o_p = float(np.mean([optimized_results[name][a]['precision'] for a in ATTR_NAMES]))
        avg_parts.append(f"{df:.2f}→{of:.2f}({cv_f1:.2f}±{cv_std:.2f})")
    print(f"  {'平均':<8s}  {avg_parts[0]:<28s}  {avg_parts[1]:<28s}  "
          f"{avg_parts[2]:<28s}  {avg_parts[3]:<28s}  {avg_parts[4]:<28s}")
    print("=" * 180)

    # 4. 保存详细对比表（含优化前后双版本 + CV）
    out_dir = PROJECT_ROOT / 'outputs'
    out_dir.mkdir(parents=True, exist_ok=True)

    detailed_rows = []
    for name in MODEL_NAMES:
        for attr in ATTR_NAMES:
            d = default_results[name][attr]
            o = optimized_results[name][attr]
            th = threshold_records[name][attr]
            cv = cv_results[name][attr]
            detailed_rows.append({
                'model': name,
                'attribute': attr,
                'default_threshold': 0.5,
                'default_recall': d['recall'],
                'default_precision': d['precision'],
                'default_f1': d['f1'],
                'optimal_threshold': th,
                'optimal_recall': o['recall'],
                'optimal_precision': o['precision'],
                'optimal_f1': o['f1'],
                'f1_improvement': round(o['f1'] - d['f1'], 4),
                'cv_f1': cv['cv_f1'],
                'cv_f1_std': cv['cv_f1_std'],
                'cv_avg_threshold': cv['avg_threshold'],
            })
    df_detailed = pd.DataFrame(detailed_rows)
    csv_detailed = out_dir / 'mastery_recovery_detailed.csv'
    df_detailed.to_csv(csv_detailed, index=False, encoding='utf-8')
    print(f"\n  已保存详细对比表 → {csv_detailed}")

    # 5. 保存汇总对比表（含 CV）
    summary_rows = []
    for name in MODEL_NAMES:
        df_list = [default_results[name][a]['f1'] for a in ATTR_NAMES]
        of_list = [optimized_results[name][a]['f1'] for a in ATTR_NAMES]
        cv_list = [cv_results[name][a]['cv_f1'] for a in ATTR_NAMES]
        cv_std_list = [cv_results[name][a]['cv_f1_std'] for a in ATTR_NAMES]
        dr_list = [default_results[name][a]['recall'] for a in ATTR_NAMES]
        dp_list = [default_results[name][a]['precision'] for a in ATTR_NAMES]
        o_r_list = [optimized_results[name][a]['recall'] for a in ATTR_NAMES]
        o_p_list = [optimized_results[name][a]['precision'] for a in ATTR_NAMES]
        summary_rows.append({
            'model': name,
            'default_avg_recall': round(float(np.mean(dr_list)), 4),
            'default_avg_precision': round(float(np.mean(dp_list)), 4),
            'default_avg_f1': round(float(np.mean(df_list)), 4),
            'optimal_avg_recall': round(float(np.mean(o_r_list)), 4),
            'optimal_avg_precision': round(float(np.mean(o_p_list)), 4),
            'optimal_avg_f1': round(float(np.mean(of_list)), 4),
            'avg_f1_improvement': round(float(np.mean(of_list)) - float(np.mean(df_list)), 4),
            'cv_avg_f1': round(float(np.mean(cv_list)), 4),
            'cv_avg_f1_std': round(float(np.mean(cv_std_list)), 4),
        })
    df_summary = pd.DataFrame(summary_rows)
    csv_summary = out_dir / 'mastery_recovery_summary.csv'
    df_summary.to_csv(csv_summary, index=False, encoding='utf-8')
    print(f"  已保存汇总对比表 → {csv_summary}")

    # 6. 绘制 F1 对比图
    fig_dir = PROJECT_ROOT / 'outputs' / 'figures'
    fig_path = fig_dir / 'mastery_recovery_f1.png'
    plot_f1_comparison(default_results, optimized_results, fig_path)


if __name__ == '__main__':
    main()
