"""
三名学生(差/中/好)认知诊断对比演示
===================================
基于 theta 均值选择差/中/好各一名学生，使用三种诊断方式对比：
  A. DINA 模型
  B. NeuralCDM 模型
  C. 自适应 Bloom 维度评估 (2-7 题)
生成 5 张可视化图并打印汇总对比表。

用法:
  python demo_diagnose_three_students.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

_PROJ_ROOT = Path(__file__).resolve().parent
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from cdm.adaptive_bloom_assessment import (
    AssessmentConductor, BLOOM_ATTRS, BLOOM_ATTRS_CN, N_ATTRS,
)

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

_DATA_DIR = _PROJ_ROOT / 'data' / 'processed'
_RAW_DIR = _PROJ_ROOT / 'data' / 'raw'
_OUT_DIR = _PROJ_ROOT / 'outputs'
_FIG_DIR = _OUT_DIR / 'figures'
_FIG_DIR.mkdir(parents=True, exist_ok=True)

COLORS = ['#e74c3c', '#f39c12', '#27ae60']
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']


def load_all_data():
    """加载所有需要用到的数据文件"""
    theta_df = pd.read_csv(_DATA_DIR / 'student_theta.csv')
    true_df = pd.read_csv(_DATA_DIR / 'student_mastery_true.csv')
    resp_df = pd.read_csv(_DATA_DIR / 'irt_responses_110.csv')

    dina_prob = pd.read_csv(_OUT_DIR / 'dina_mastery_prob.csv')
    dina_bin = pd.read_csv(_OUT_DIR / 'dina_mastery_binary.csv')
    neural_prob = pd.read_csv(_OUT_DIR / 'neuralcdm_mastery_prob.csv')
    neural_bin = pd.read_csv(_OUT_DIR / 'neuralcdm_mastery_binary.csv')

    Q = np.load(_OUT_DIR / 'q_matrix_110.npy')
    relation_matrix = np.load(_OUT_DIR / 'bloom_relation_matrix.npy')

    items = []
    with open(_RAW_DIR / 'items_110.jsonl', 'r', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))

    item_ids = [c for c in resp_df.columns if c != 'student_id']

    return {
        'theta_df': theta_df,
        'true_df': true_df,
        'resp_df': resp_df,
        'dina_prob': dina_prob,
        'dina_bin': dina_bin,
        'neural_prob': neural_prob,
        'neural_bin': neural_bin,
        'Q': Q,
        'relation_matrix': relation_matrix,
        'items': items,
        'item_ids': item_ids,
    }


def select_three_students(theta_df):
    """按 theta 均值选三名学生：差、中、好"""
    theta_vals = theta_df[['theta1', 'theta2', 'theta3']].values
    theta_mean = theta_vals.mean(axis=1)
    sorted_indices = np.argsort(theta_mean)
    n = len(sorted_indices)

    selected = [
        (sorted_indices[0], '差生'),
        (sorted_indices[n // 2], '中等生'),
        (sorted_indices[-1], '好生'),
    ]

    for idx, label in selected:
        sid = theta_df.iloc[idx]['student_id']
        tm = theta_vals[idx].mean()
        print(f"  选中 {label}: {sid}  (theta_mean={tm:.3f})")

    return selected


def get_student_data(data, student_id):
    """提取单名学生的所有诊断数据"""
    theta_row = data['theta_df'][data['theta_df']['student_id'] == student_id].iloc[0]
    true_row = data['true_df'][data['true_df']['student_id'] == student_id].iloc[0]
    resp_row = data['resp_df'][data['resp_df']['student_id'] == student_id].iloc[0]
    dina_row = data['dina_prob'][data['dina_prob']['student_id'] == student_id].iloc[0]
    neural_row = data['neural_prob'][data['neural_prob']['student_id'] == student_id].iloc[0]
    dina_bin_row = data['dina_bin'][data['dina_bin']['student_id'] == student_id].iloc[0]
    neural_bin_row = data['neural_bin'][data['neural_bin']['student_id'] == student_id].iloc[0]

    theta = theta_row[['theta1', 'theta2', 'theta3']].values.astype(float)
    true_mastery = true_row[ATTR_NAMES].values.astype(float)
    responses = resp_row[data['item_ids']].values.astype(int)
    dina_mastery = dina_row[ATTR_NAMES].values.astype(float)
    neural_mastery = neural_row[ATTR_NAMES].values.astype(float)
    dina_binary = dina_bin_row[ATTR_NAMES].values.astype(float)
    neural_binary = neural_bin_row[ATTR_NAMES].values.astype(float)
    accuracy = responses.mean()

    return {
        'student_id': student_id,
        'theta': theta,
        'theta_mean': theta.mean(),
        'true_mastery': true_mastery,
        'responses': responses,
        'accuracy': accuracy,
        'dina_mastery': dina_mastery,
        'neural_mastery': neural_mastery,
        'dina_binary': dina_binary,
        'neural_binary': neural_binary,
    }


def run_adaptive_assessment(data, student_idx, student_id):
    """对单个学生运行自适应 Bloom 评估"""
    print(f"\n{'='*50}")
    print(f"  自适应评估: {student_id}")
    print(f"{'='*50}")

    resp_df = data['resp_df']
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses_matrix = resp_df[item_ids].values
    response_student_ids = resp_df['student_id'].tolist()

    historical_mastery = pd.read_csv(
        _OUT_DIR / 'neuralcdm_mastery_prob.csv'
    )[ATTR_NAMES].values
    historical_ids = pd.read_csv(
        _OUT_DIR / 'neuralcdm_mastery_prob.csv'
    )['student_id'].tolist()

    item_difficulty = 1.0 - responses_matrix.mean(axis=0)

    conductor = AssessmentConductor(
        Q=data['Q'],
        relation_matrix=data['relation_matrix'],
        historical_mastery=historical_mastery,
        historical_ids=historical_ids,
        threshold_std=0.15,
        max_items=7,
        cf_top_k=5,
        cf_base_alpha=0.3,
        item_strategy='info_gain',
        min_items_before_confirm=3,
        initial_strategy='reliable',
        item_difficulty=item_difficulty,
    )

    result = conductor.run_assessment(
        student_idx=student_idx,
        responses_matrix=responses_matrix,
        response_student_ids=response_student_ids,
        verbose=False,
    )

    print(f"  做题数: {result.n_items_used}, 全部确认: {'是' if result.converged else '否'}")
    for k in range(N_ATTRS):
        ck = "[Y]" if result.confirmed_mask[k] else "[ ]"
        print(f"    {ck} {BLOOM_ATTRS_CN[k]}: {result.final_mastery[k]:.3f} "
              f"(σ={1.0 - result.final_confidence[k]:.3f})")

    return result


def compute_attr_accuracy(student_data, Q):
    """按属性计算学生的作答正确率"""
    responses = student_data['responses']
    attr_correct = np.zeros(N_ATTRS)
    attr_total = np.zeros(N_ATTRS)

    for j in range(Q.shape[0]):
        if responses[j] == 1:
            attr_correct += Q[j]
        attr_total += Q[j]

    attr_accuracy = np.divide(attr_correct, attr_total,
                              out=np.zeros_like(attr_correct, dtype=float),
                              where=attr_total > 0)
    return attr_accuracy


def _diagnosis_metrics(pred_prob, pred_binary, true_binary):
    """计算诊断准确率指标"""
    acc = (pred_binary == true_binary).mean()
    rmse = np.sqrt(np.mean((pred_prob - true_binary) ** 2))
    return acc, rmse


# ════════════════════════════════════════════════════════════
#  可视化 (保留 5 张核心图)
# ════════════════════════════════════════════════════════════

def plot_radar(students_data, labels, save_path):
    """图1: 雷达图 — 三学生真实掌握叠加"""
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={'polar': True})
    angles = np.linspace(0, 2 * np.pi, N_ATTRS, endpoint=False).tolist()
    angles += angles[:1]

    for i, sdata in enumerate(students_data):
        values = sdata['true_mastery'].tolist()
        values += values[:1]
        ax.fill(angles, values, alpha=0.15, color=COLORS[i])
        ax.plot(angles, values, color=COLORS[i], linewidth=2,
                label=f"{labels[i]} ({sdata['student_id'][-3:]})")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(BLOOM_ATTRS_CN, fontsize=12)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
    ax.set_title('三学生真实掌握雷达图',
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 雷达图 -> {save_path.name}")


def plot_model_comparison(students_data, labels, adapt_results, save_path):
    """图2: 柱状图 — 真实 vs DINA vs NeuralCDM vs 自适应评估"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)

    for i, (sdata, label) in enumerate(zip(students_data, labels)):
        ax = axes[i]
        x = np.arange(N_ATTRS)
        width = 0.2

        ax.bar(x - 1.5 * width, sdata['true_mastery'], width, label='真实',
               color='#2c3e50', alpha=0.8)
        ax.bar(x - 0.5 * width, sdata['dina_mastery'], width, label='DINA',
               color='#3498db', alpha=0.8)
        ax.bar(x + 0.5 * width, sdata['neural_mastery'], width, label='NeuralCDM',
               color='#9b59b6', alpha=0.8)

        if adapt_results and adapt_results[i] is not None:
            adapt_vals = adapt_results[i].final_mastery
            ax.bar(x + 1.5 * width, adapt_vals, width, label='自适应评估',
                   color='#e67e22', alpha=0.8)

        ax.set_title(f"{label} ({sdata['student_id'][-3:]})",
                     fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(BLOOM_ATTRS_CN, fontsize=8, rotation=20)
        ax.set_ylim(0, 1.1)
        ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    axes[0].legend(fontsize=8, loc='upper left')
    fig.suptitle('三种诊断方式的掌握概率对比', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 模型对比 -> {save_path.name}")


def plot_adaptive_path(students_data, labels, adapt_results, save_path):
    """图3: 自适应评估路径图 — 每步各维度均值变化"""
    has_result = [r is not None for r in adapt_results]
    if not any(has_result):
        print(f"  [跳过] 无自适应评估结果")
        return

    fig, axes = plt.subplots(1, sum(has_result), figsize=(6 * sum(has_result), 5),
                             squeeze=False)
    axes = axes[0]

    plot_idx = 0
    for i, (sdata, label, result) in enumerate(zip(students_data, labels, adapt_results)):
        if result is None:
            continue
        ax = axes[plot_idx]
        steps = [h.step for h in result.history]
        means = np.array([h.mastery_mean for h in result.history])

        for k in range(N_ATTRS):
            ax.plot(steps, means[:, k], marker='o', linewidth=2,
                    label=BLOOM_ATTRS_CN[k])

        ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax.set_title(f"{label} ({sdata['student_id'][-3:]}, {result.n_items_used}题)",
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('评估步数', fontsize=10)
        ax.set_ylabel('掌握概率', fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.legend(fontsize=7, ncol=2)
        plot_idx += 1

    fig.suptitle('自适应评估 — 各维度掌握度变化路径', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 自适应路径 -> {save_path.name}")


def plot_accuracy_comparison(students_data, labels, Q, save_path):
    """图4: 正确率对比 — 整体 + 各属性"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 左: 整体正确率
    ax = axes[0]
    accs = [sdata['accuracy'] for sdata in students_data]
    bars = ax.bar(labels, accs, color=COLORS, alpha=0.8, width=0.5)
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f'{acc:.1%}', ha='center', va='bottom', fontsize=11,
                fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.set_ylabel('正确率', fontsize=11)
    ax.set_title('整体答题正确率', fontsize=13, fontweight='bold')
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    # 右: 各属性正确率
    ax = axes[1]
    x = np.arange(N_ATTRS)
    width = 0.25

    for i, (sdata, label) in enumerate(zip(students_data, labels)):
        attr_acc = compute_attr_accuracy(sdata, Q)
        ax.bar(x + (i - 1) * width, attr_acc, width, label=label,
               color=COLORS[i], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(BLOOM_ATTRS_CN, fontsize=9, rotation=20)
    ax.set_ylabel('正确率', fontsize=11)
    ax.set_title('各属性题目作答正确率', fontsize=13, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 正确率对比 -> {save_path.name}")


def plot_theta_distribution(theta_df, selected, labels, save_path):
    """图5: 能力分布散点图 — 标注三学生位置"""
    theta_vals = theta_df[['theta1', 'theta2', 'theta3']].values

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    dim_labels = ['theta1 (记忆+理解)', 'theta2 (应用+分析)', 'theta3 (评价+创造)']

    for d in range(3):
        ax = axes[d]
        ax.scatter(range(len(theta_vals)), theta_vals[:, d],
                   alpha=0.4, s=20, color='#95a5a6', edgecolors='none')
        for i, (idx, label) in enumerate(selected):
            ax.scatter(idx, theta_vals[idx, d], color=COLORS[i],
                       s=120, edgecolors='white', linewidth=1.5,
                       zorder=5, label=f"{label} (idx={idx})")
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5, alpha=0.5)
        ax.set_xlabel('学生索引', fontsize=10)
        ax.set_ylabel(dim_labels[d], fontsize=10)
        ax.set_title(dim_labels[d], fontsize=12, fontweight='bold')

    axes[0].legend(fontsize=8, loc='upper left')
    fig.suptitle('学生三维能力分布（标注三类学生位置）',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 能力分布 -> {save_path.name}")


def generate_all_charts(students_data, labels, selected, adapt_results,
                        theta_df, Q):
    """生成全部 5 张可视化图"""
    print(f"\n{'='*50}")
    print("  生成可视化图表")
    print(f"{'='*50}")

    plot_radar(students_data, labels, _FIG_DIR / 'three_students_radar.png')
    plot_model_comparison(students_data, labels, adapt_results,
                          _FIG_DIR / 'three_students_model_comparison.png')
    plot_adaptive_path(students_data, labels, adapt_results,
                       _FIG_DIR / 'three_students_adaptive_path.png')
    plot_accuracy_comparison(students_data, labels, Q,
                             _FIG_DIR / 'three_students_accuracy.png')
    plot_theta_distribution(theta_df, selected, labels,
                            _FIG_DIR / 'three_students_theta_distribution.png')


def print_summary(students_data, labels, selected, adapt_results):
    """打印控制台汇总对比表"""
    print(f"\n{'='*65}")
    print(f"  差 / 中 / 好 三类学生认知诊断对比汇总")
    print(f"{'='*65}")

    acc_rows = []

    for i, (sdata, label) in enumerate(zip(students_data, labels)):
        sid = sdata['student_id']
        theta = sdata['theta']
        tm = sdata['theta_mean']
        true_bin = sdata['true_mastery'].astype(int)

        dina_bin = sdata['dina_binary'].astype(int)
        neural_bin = sdata['neural_binary'].astype(int)
        dina_acc, dina_rmse = _diagnosis_metrics(
            sdata['dina_mastery'], dina_bin, true_bin)
        neural_acc, neural_rmse = _diagnosis_metrics(
            sdata['neural_mastery'], neural_bin, true_bin)

        adapt_acc, adapt_rmse, r = None, None, None
        if adapt_results[i] is not None:
            r = adapt_results[i]
            adapt_bin = (r.final_mastery >= 0.5).astype(int)
            adapt_acc, adapt_rmse = _diagnosis_metrics(
                r.final_mastery, adapt_bin, true_bin)

        acc_rows.append((label, sid, dina_acc, dina_rmse,
                         neural_acc, neural_rmse, adapt_acc, adapt_rmse))

        print(f"\n  [{label}]  {sid}")
        print(f"  {'─'*40}")
        print(f"  theta:  ({theta[0]:+.3f}, {theta[1]:+.3f}, {theta[2]:+.3f})  "
              f"均值={tm:+.3f}")
        print(f"  整体正确率: {sdata['accuracy']:.1%}")

        print(f"\n  属性掌握概率对比:")
        header = f"  {'属性':<8} {'真实':<8} {'DINA':<8} {'NeuralCDM':<8}"
        if adapt_results[i] is not None:
            header += f" {'自适应':<8} {'确认':<6}"
        print(header)

        for k in range(N_ATTRS):
            true_v = sdata['true_mastery'][k]
            dina_v = sdata['dina_mastery'][k]
            neural_v = sdata['neural_mastery'][k]
            line = (f"  {BLOOM_ATTRS_CN[k]:<8} {true_v:<8.3f} "
                    f"{dina_v:<8.3f} {neural_v:<8.3f}")
            if adapt_results[i] is not None:
                adapt_v = r.final_mastery[k]
                ck = "Y" if r.confirmed_mask[k] else " "
                line += f" {adapt_v:<8.3f} {ck:<6}"
            print(line)

        print(f"\n  诊断准确率 (与真实掌握对比):")
        print(f"    DINA:          分类准确率={dina_acc:.1%}, RMSE={dina_rmse:.4f}")
        print(f"    NeuralCDM:     分类准确率={neural_acc:.1%}, RMSE={neural_rmse:.4f}")
        if adapt_results[i] is not None:
            print(f"    自适应评估:     分类准确率={adapt_acc:.1%}, RMSE={adapt_rmse:.4f}  "
                  f"(做题{r.n_items_used}题)")
            print(f"  {'─'*40}")
            print(f"  自适应评估: {r.n_items_used} 题, "
                  f"确认 {int(r.confirmed_mask.sum())}/6 维度, "
                  f"{'全部收敛' if r.converged else '部分收敛'}")
            adapt_bin_str = ', '.join(
                f"{BLOOM_ATTRS_CN[k]}={int(adapt_bin[k])}"
                for k in range(N_ATTRS)
            )
            print(f"  自适应掌握二值: {adapt_bin_str}")

        mastered_true = [BLOOM_ATTRS_CN[k] for k in range(N_ATTRS) if true_bin[k]]
        weak_true = [BLOOM_ATTRS_CN[k] for k in range(N_ATTRS) if not true_bin[k]]
        mastered_neural = [BLOOM_ATTRS_CN[k] for k in range(N_ATTRS) if neural_bin[k]]
        weak_neural = [BLOOM_ATTRS_CN[k] for k in range(N_ATTRS) if not neural_bin[k]]

        print(f"\n  真实掌握: {', '.join(mastered_true) if mastered_true else '无'}")
        print(f"  真实薄弱: {', '.join(weak_true) if weak_true else '无'}")
        print(f"  NeuralCDM诊断掌握: {', '.join(mastered_neural) if mastered_neural else '无'}")
        print(f"  NeuralCDM诊断薄弱: {', '.join(weak_neural) if weak_neural else '无'}")

    # 汇总对比表
    print(f"\n{'='*65}")
    print(f"  三学生关键指标对比")
    print(f"{'='*65}")
    header = (f"  {'类别':<8} {'学生ID':<14} {'θ均值':<8} {'正确率':<9} "
              f"{'掌握数':<7} {'DINA准确率':<12} {'NeuralCDM准确率':<14}")
    if adapt_results[0] is not None:
        header += f" {'自适应准确率':<13} {'题数':<6}"
    print(header)
    print(f"  {'─'*90}")

    for i, (sdata, label) in enumerate(zip(students_data, labels)):
        mastered_count = int(sdata['true_mastery'].sum())
        row = acc_rows[i]
        line = (f"  {label:<8} {sdata['student_id']:<14} "
                f"{sdata['theta_mean']:<+8.3f} {sdata['accuracy']:<9.1%} "
                f"{mastered_count}/6{'':<4} {row[2]:<11.1%} {row[4]:<13.1%}")
        if adapt_results[i] is not None:
            line += f" {row[6]:<12.1%} {adapt_results[i].n_items_used}题"
        print(line)

    # 三学生平均诊断准确率
    avg_dina = np.mean([r[2] for r in acc_rows])
    avg_neural = np.mean([r[4] for r in acc_rows])
    print(f"\n  三学生平均诊断准确率:")
    print(f"    DINA:            {avg_dina:.1%}")
    print(f"    NeuralCDM:       {avg_neural:.1%}")
    if adapt_results[0] is not None:
        avg_adapt = np.mean([r[6] for r in acc_rows if r[6] is not None])
        print(f"    自适应评估:      {avg_adapt:.1%}")

    print(f"\n  图表文件已保存至: {_FIG_DIR}/")
    for fname in ['three_students_radar.png',
                  'three_students_model_comparison.png',
                  'three_students_adaptive_path.png',
                  'three_students_accuracy.png',
                  'three_students_theta_distribution.png']:
        fpath = _FIG_DIR / fname
        status = '[OK]' if fpath.exists() else '[--]'
        print(f"    {status} {fname}")


def main():
    print("=" * 65)
    print("  三名学生(差/中/好)认知诊断对比演示")
    print("=" * 65)

    print("\n[1/5] 加载数据...")
    data = load_all_data()

    print("\n[2/5] 按 theta 均值选择学生...")
    selected = select_three_students(data['theta_df'])

    print("\n[3/5] 提取诊断数据...")
    students_data = []
    for idx, label in selected:
        sid = data['theta_df'].iloc[idx]['student_id']
        students_data.append(get_student_data(data, sid))

    print("\n[4/5] 运行自适应 Bloom 评估...")
    adapt_results = []
    for i, (idx, label) in enumerate(selected):
        sid = data['theta_df'].iloc[idx]['student_id']
        adapt_results.append(run_adaptive_assessment(data, idx, sid))

    print("\n[5/5] 生成可视化图表...")
    labels = ['差生', '中等生', '好生']
    generate_all_charts(students_data, labels, selected, adapt_results,
                        data['theta_df'], data['Q'])
    print_summary(students_data, labels, selected, adapt_results)

    print(f"\n{'='*65}")
    print("  全部完成!")
    print(f"{'='*65}")


if __name__ == '__main__':
    main()
