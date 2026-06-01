"""
可视化工具 — 生成论文所需的四张补充图表
========================================

图1: 学生×属性掌握热力图（真实 vs 诊断）
图2: 题目×属性置信度热力图
图3: 题目难度-区分度散点图
图4: 学生多维能力散点图

每张图生成前检查输出文件是否存在，存在则跳过。
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns

# ------------------------------------------------------------
# 全局设置
# ------------------------------------------------------------
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

_ROOT = Path(__file__).resolve().parent.parent
_DATA_PROCESSED = _ROOT / 'data' / 'processed'
_DATA_RAW = _ROOT / 'data' / 'raw'
_OUTPUTS = _ROOT / 'outputs'
_FIG_DIR = _OUTPUTS / 'figures'

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
ATTR_LABELS = ['记忆', '理解', '应用', '分析', '评价', '创造']

_FIG_DIR.mkdir(parents=True, exist_ok=True)


# ════════════════════════════════════════════════════════════
# 图1: 学生×属性掌握热力图
# ════════════════════════════════════════════════════════════

def plot_student_heatmap():
    """生成 DINA诊断 vs 真实掌握 vs NeuralCDM诊断 的三联热力图.
    
    左图: DINA 诊断掌握
    中图: 真实掌握
    右图: NeuralCDM 诊断掌握
    
    热力图颜色: 白→蓝 (0→1)
    """
    out_path = _FIG_DIR / 'student_heatmap.png'

    true_df = pd.read_csv(_DATA_PROCESSED / 'student_mastery_true.csv')
    dina_df = pd.read_csv(_OUTPUTS / 'dina_mastery_binary.csv')
    neuralcdm_df = pd.read_csv(_OUTPUTS / 'neuralcdm_mastery_binary.csv')

    true_mat = true_df[ATTR_NAMES].values
    dina_mat = dina_df[ATTR_NAMES].values
    neuralcdm_mat = neuralcdm_df[ATTR_NAMES].values

    dina_accuracy = (true_mat == dina_mat).mean()
    neuralcdm_accuracy = (true_mat == neuralcdm_mat).mean()

    fig, axes = plt.subplots(1, 3, figsize=(14, 10))

    cmap = LinearSegmentedColormap.from_list('white_blue', ['#ffffff', '#2166ac'], N=256)

    ytick_labels = [f'{i+1}' if (i + 1) % 10 == 0 else '' for i in range(len(true_mat))]

    sns.heatmap(dina_mat, ax=axes[0], cmap=cmap, vmin=0, vmax=1,
                cbar=False, xticklabels=ATTR_LABELS,
                yticklabels=ytick_labels,
                linewidths=0.3, linecolor='white')
    axes[0].set_title(f'DINA 诊断\n(准确率 {dina_accuracy:.1%})', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xlabel('认知属性', fontsize=10)
    axes[0].set_ylabel('学生编号', fontsize=10)
    axes[0].tick_params(axis='both', labelsize=9)

    sns.heatmap(true_mat, ax=axes[1], cmap=cmap, vmin=0, vmax=1,
                cbar=False, xticklabels=ATTR_LABELS,
                yticklabels=ytick_labels,
                linewidths=0.3, linecolor='white')
    axes[1].set_title('真实掌握', fontsize=12, fontweight='bold', pad=10)
    axes[1].set_xlabel('认知属性', fontsize=10)
    axes[1].set_ylabel('')
    axes[1].tick_params(axis='both', labelsize=9)
    axes[1].set_yticklabels([])

    sns.heatmap(neuralcdm_mat, ax=axes[2], cmap=cmap, vmin=0, vmax=1,
                cbar=True, xticklabels=ATTR_LABELS,
                yticklabels=ytick_labels,
                linewidths=0.3, linecolor='white',
                cbar_kws={'label': '掌握概率', 'shrink': 0.8})
    axes[2].set_title(f'NeuralCDM 诊断\n(准确率 {neuralcdm_accuracy:.1%})', fontsize=12, fontweight='bold', pad=10)
    axes[2].set_xlabel('认知属性', fontsize=10)
    axes[2].set_ylabel('')
    axes[2].tick_params(axis='both', labelsize=9)
    axes[2].set_yticklabels([])

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 已保存 → {out_path}")


# ════════════════════════════════════════════════════════════
# 图2: 题目×属性置信度热力图
# ════════════════════════════════════════════════════════════

def plot_item_heatmap():
    """生成 Q 矩阵热力图.
    
    使用不同颜色的色块区分，类似 model_comparison 的风格
    """
    out_path = _FIG_DIR / 'item_heatmap.png'

    Q = np.load(_OUTPUTS / 'q_matrix_110.npy')
    soft = np.load(_OUTPUTS / 'q_soft_weights_110.npy')

    avg_conf = soft.mean(axis=1)

    fig, ax = plt.subplots(figsize=(8, 12))

    display_data = np.zeros((110, 6))
    
    colors_map = {
        0: '#d3d3d3',
        1: '#a8c5d9',
        2: '#8dbf8d',
        3: '#d4a574',
        4: '#c78b8b',
        5: '#a08cb8'
    }
    
    for i in range(110):
        for j in range(6):
            if Q[i, j] == 1:
                conf = soft[i, j]
                if conf < 0.5:
                    display_data[i, j] = 1
                elif conf < 0.6:
                    display_data[i, j] = 2
                elif conf < 0.7:
                    display_data[i, j] = 3
                elif conf < 0.85:
                    display_data[i, j] = 4
                else:
                    display_data[i, j] = 5
            else:
                display_data[i, j] = 0
    
    from matplotlib.colors import ListedColormap, BoundaryNorm
    colors = [colors_map[0], colors_map[1], colors_map[2], colors_map[3], colors_map[4], colors_map[5]]
    cmap = ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    norm = BoundaryNorm(bounds, cmap.N)

    ytick_labels = [f'{i+1}' if (i + 1) % 10 == 0 else '' for i in range(110)]

    im = ax.imshow(display_data, cmap=cmap, norm=norm, aspect='auto')
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8, ticks=[0, 1, 2, 3, 4, 5])
    cbar.set_ticklabels(['未标注', '低(<0.5)', '中(0.5-0.6)', 
                         '良(0.6-0.7)', '高(0.7-0.85)', '极高(>0.85)'])
    cbar.set_label('置信度等级', fontsize=10)
    
    ax.set_xticks(range(len(ATTR_LABELS)))
    ax.set_xticklabels(ATTR_LABELS, fontsize=10)
    ax.set_yticks(range(110))
    ax.set_yticklabels(ytick_labels, fontsize=9)
    
    ax.set_title('题目×属性 Q矩阵\n(颜色 = LLM置信度等级)', 
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel('布鲁姆认知属性', fontsize=11)
    ax.set_ylabel('题目编号', fontsize=11)

    labeled_count = Q.sum()
    stats_text = f'已标注属性数: {int(labeled_count)} | 平均置信度: {soft[Q==1].mean():.2f}'
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=9, 
             style='italic', color='#555555')

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    plt.savefig(str(out_path), dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 已保存 -> {out_path}")


# ════════════════════════════════════════════════════════════
# 图3: 题目难度-区分度散点图
# ════════════════════════════════════════════════════════════

def _load_item_difficulty_map() -> dict[str, str]:
    """从 items_110.jsonl 加载每道题的难度类别 {item_id: 'easy'|'medium'|'hard'}."""
    mapping = {}
    path = _DATA_RAW / 'items_110.jsonl'
    if not path.exists():
        return mapping
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                mapping[obj['id']] = obj.get('difficulty', 'medium')
    return mapping


def plot_item_scatter():
    """生成题目难度-平均区分度散点图."""
    out_path = _FIG_DIR / 'item_scatter.png'
    if out_path.exists():
        print(f"[跳过] {out_path.name} 已存在")
        return

    params_df = pd.read_csv(_DATA_PROCESSED / 'item_params.csv')
    diff_map = _load_item_difficulty_map()

    # 计算平均区分度
    params_df['a_mean'] = (params_df['a1'] + params_df['a2'] + params_df['a3']) / 3

    # 映射难度类别
    params_df['difficulty_label'] = params_df['item_id'].map(diff_map).fillna('medium')

    # 颜色映射
    color_map = {'easy': '#2ecc71', 'medium': '#f39c12', 'hard': '#e74c3c'}
    label_map = {'easy': '简单', 'medium': '中等', 'hard': '困难'}
    colors = params_df['difficulty_label'].map(color_map)
    labels_uniq = params_df['difficulty_label'].unique()

    fig, ax = plt.subplots(figsize=(10, 7))

    # 按难度绘制，确保图例正确
    for cat in ['easy', 'medium', 'hard']:
        subset = params_df[params_df['difficulty_label'] == cat]
        if subset.empty:
            continue
        ax.scatter(subset['b'], subset['a_mean'],
                   c=color_map[cat], label=label_map[cat],
                   s=50, alpha=0.8, edgecolors='gray', linewidth=0.5)

    # 标注题目编号
    for i, row in params_df.iterrows():
        ax.annotate(str(i + 1), (row['b'], row['a_mean']),
                    fontsize=7, ha='center', va='bottom',
                    alpha=0.7)

    ax.set_xlabel('难度参数 (b)', fontsize=12)
    ax.set_ylabel('平均区分度 (a1+a2+a3)/3', fontsize=12)
    ax.set_title('题目难度-区分度分布', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11, title='难度等级')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 已保存 → {out_path}")


# ════════════════════════════════════════════════════════════
# 图4: 学生多维能力散点图
# ════════════════════════════════════════════════════════════

def plot_student_scatter():
    """生成多维能力两两散点图，颜色映射整体正确率."""
    out_path = _FIG_DIR / 'student_scatter.png'
    if out_path.exists():
        print(f"[跳过] {out_path.name} 已存在")
        return

    theta_df = pd.read_csv(_DATA_PROCESSED / 'student_theta.csv')
    resp_df = pd.read_csv(_DATA_PROCESSED / 'irt_responses_110.csv')

    # 计算每名学生的整体正确率
    item_cols = [c for c in resp_df.columns if c != 'student_id']
    accuracies = resp_df[item_cols].mean(axis=1).values  # (100,)

    theta1 = theta_df['theta1'].values
    theta2 = theta_df['theta2'].values
    theta3 = theta_df['theta3'].values

    # 子图定义: (x, y, xlabel, ylabel)
    pairs = [
        (theta1, theta2, 'θ1 (记忆+理解)', 'θ2 (应用+分析)'),
        (theta1, theta3, 'θ1 (记忆+理解)', 'θ3 (评价+创造)'),
        (theta2, theta3, 'θ2 (应用+分析)', 'θ3 (评价+创造)'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    axes_flat = [axes[0, 0], axes[0, 1], axes[1, 0]]
    ax_legend = axes[1, 1]  # 右下角放图例

    for ax, (x, y, xlabel, ylabel) in zip(axes_flat, pairs):
        sc = ax.scatter(x, y, c=accuracies, cmap='coolwarm',
                        vmin=0, vmax=1, s=30, alpha=0.7,
                        edgecolors='gray', linewidth=0.3)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)

        # Pearson r
        r = np.corrcoef(x, y)[0, 1]
        ax.text(0.05, 0.95, f'Pearson r = {r:.3f}',
                transform=ax.transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        ax.grid(alpha=0.3)

    # 右侧空白子图放颜色条 + 图例说明
    ax_legend.axis('off')
    cbar = fig.colorbar(sc, ax=ax_legend, orientation='horizontal',
                        fraction=0.6, pad=0.2)
    cbar.set_label('整体正确率', fontsize=10)

    fig.suptitle('学生多维能力分布', fontsize=15, fontweight='bold', y=0.98)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(str(out_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 已保存 → {out_path}")


# ════════════════════════════════════════════════════════════
# 图5: 学生雷达图
# ════════════════════════════════════════════════════════════

def plot_student_radar():
    """生成典型学生（优/中/差）的六属性雷达图.
    
    读取 Conf-NeuralCDM 的连续掌握概率，选取三名典型学生：
    - 优：平均掌握概率最高
    - 中：平均掌握概率居中
    - 差：平均掌握概率最低
    
    输出三张并排雷达图，每张六轴（六个属性），范围[0,1]。
    """
    out_path = _FIG_DIR / 'student_radar.png'
    
    prob_df = pd.read_csv(_OUTPUTS / 'conf_neuralcdm_mastery_prob.csv')
    
    avg_prob = prob_df[ATTR_NAMES].mean(axis=1).values
    sorted_idx = np.argsort(avg_prob)
    
    n_students = len(prob_df)
    poor_idx = sorted_idx[0]
    mid_idx = sorted_idx[n_students // 2]
    good_idx = sorted_idx[-1]
    
    poor_data = prob_df[ATTR_NAMES].iloc[poor_idx].values
    mid_data = prob_df[ATTR_NAMES].iloc[mid_idx].values
    good_data = prob_df[ATTR_NAMES].iloc[good_idx].values
    
    angles = np.linspace(0, 2 * np.pi, len(ATTR_NAMES), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])
    
    poor_data = np.concatenate([poor_data, [poor_data[0]]])
    mid_data = np.concatenate([mid_data, [mid_data[0]]])
    good_data = np.concatenate([good_data, [good_data[0]]])
    
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), subplot_kw=dict(polar=True))
    
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    labels = ['差生', '中生', '优生']
    titles = [
        f'差生 (学生{poor_idx + 1})\n平均掌握: {avg_prob[poor_idx]:.2f}',
        f'中生 (学生{mid_idx + 1})\n平均掌握: {avg_prob[mid_idx]:.2f}',
        f'优生 (学生{good_idx + 1})\n平均掌握: {avg_prob[good_idx]:.2f}'
    ]
    data_list = [poor_data, mid_data, good_data]
    
    for ax, data, color, label, title in zip(axes, data_list, colors, labels, titles):
        ax.plot(angles, data, color=color, linewidth=2, linestyle='solid')
        ax.fill(angles, data, color=color, alpha=0.25)
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(ATTR_LABELS, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
        
        for i, (angle, val) in enumerate(zip(angles[:-1], data[:-1])):
            ax.annotate(f'{val:.2f}',
                        xy=(angle, val),
                        xytext=(angle, val + 0.1),
                        fontsize=9, ha='center', va='bottom',
                        color=color, fontweight='bold')
        
        ax.set_title(title, fontsize=11, fontweight='bold', pad=15)
    
    fig.suptitle('典型学生认知属性掌握雷达图 (Conf-NeuralCDM)', 
                 fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    plt.savefig(str(out_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  [OK] 已保存 → {out_path}")


# ════════════════════════════════════════════════════════════
# 主函数
# ════════════════════════════════════════════════════════════

def main():
    """依次检查图表是否已存在，缺失则生成."""
    print("=" * 55)
    print("  检查并生成缺失的图表")
    print("=" * 55)

    plot_student_heatmap()
    plot_item_heatmap()
    plot_item_scatter()
    plot_student_scatter()
    plot_student_radar()

    print("=" * 55)
    print("  全部完成")
    print("=" * 55)


if __name__ == '__main__':
    main()
