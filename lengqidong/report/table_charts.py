"""
为尚未制图的表格生成可视化图表
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'outputs' / 'figures'
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'Microsoft YaHei',
    'font.size': 11,
    'axes.unicode_minus': False,
    'figure.dpi': 150,
})

DIMS_CN = ['记忆', '理解', '应用', '分析', '评价', '创造']
DIMS_EN = ['memory', 'comprehension', 'application', 'analysis', 'evaluation', 'creation']

def try_font():
    try:
        fig, ax = plt.subplots()
        ax.set_title('测试中文字体')
        plt.close(fig)
        return True
    except Exception:
        plt.rcParams['font.family'] = 'sans-serif'
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        return False

try_font()


def chart_bootstrap_ci():
    df = pd.read_csv(ROOT / 'outputs' / 'bootstrap_ci.csv')
    models = df['model'].values
    x = np.arange(len(models))
    w = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - w, df['attr_lo'], w * 0.5, label='属性 ACC 下限', color='#4ECDC4')
    ax.bar(x, df['pred_lo'], w * 0.5, label='预测 ACC 下限', color='#FF6B6B')
    ax.bar(x + w, df['auc_lo'], w * 0.5, label='AUC 下限', color='#45B7D1')
    for i, m in enumerate(models):
        lo, hi = df.loc[i, 'attr_lo'], df.loc[i, 'attr_hi']
        ax.plot([i - 0.15, i + 0.15], [lo, lo], 'k-', lw=1)
        ax.plot([i - 0.15, i + 0.15], [hi, hi], 'k-', lw=1)
        ax.plot([i, i], [lo, hi], 'k-', lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel('95% 置信区间')
    ax.set_title('Bootstrap 95% CI (n=1000)')
    ax.legend(fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'bootstrap_ci.png')
    plt.close()
    print(f'  [OK] bootstrap_ci.png')


def chart_chain_ablation():
    df = pd.read_csv(ROOT / 'outputs' / 'ablation_chain_reasoning.csv')
    metrics = ['Q 题目匹配率', 'Q 属性准确率', '诊断属性准确率', 'RMSE']
    cols = ['q_item_acc', 'q_attr_acc', 'diag_attr_acc', 'rmse']

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    colors = ['#4ECDC4', '#FF6B6B']
    for ax, metric, col in zip(axes, metrics, cols):
        vals = df[col].values
        labels = [m[:4] for m in df['method'].values]
        bars = ax.bar(labels, vals, color=colors, width=0.5)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{v:.4f}', ha='center', va='bottom', fontsize=9)
        ax.set_title(metric, fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    plt.suptitle('链式推理 vs 单层 Prompt 消融对比', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'ablation_chain_reasoning.png')
    plt.close()
    print(f'  [OK] ablation_chain_reasoning.png')


def chart_voting_consistency():
    df = pd.read_csv(ROOT / 'outputs' / 'voting_consistency.csv')
    attrs = df['属性'].values
    categories = ['全票通过', '两票通过', '一票通过', '零票通过']
    colors = ['#2ECC71', '#F1C40F', '#E67E22', '#E74C3C']

    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = np.zeros(len(attrs))
    for j, cat in enumerate(categories):
        vals = df[cat].values
        bars = ax.barh(attrs, vals, left=bottom, label=cat, color=colors[j])
        bottom += vals

    for i, (_, row) in enumerate(df.iterrows()):
        rate = row['一致率']
        ax.text(110, i, f' 一致率: {rate}', va='center', fontsize=9)

    ax.set_xlabel('题目数')
    ax.set_title('Q 矩阵投票一致性 (5 轮 LLM 标注)', fontsize=13)
    ax.legend(fontsize=9, loc='lower right')
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'voting_consistency.png')
    plt.close()
    print(f'  [OK] voting_consistency.png')


def chart_q_distribution():
    df = pd.read_csv(ROOT / 'outputs' / 'q_matrix_distribution.csv')
    attrs = df['属性'].values
    counts = df['考查题数'].values
    pcts = df['占比'].values

    fig, ax = plt.subplots(figsize=(8, 4))
    colors_bar = ['#3498DB'] * len(attrs)
    colors_bar[-1] = '#E74C3C'
    colors_bar[-2] = '#E74C3C'
    bars = ax.bar(attrs, counts, color=colors_bar, width=0.6)
    for bar, c, p in zip(bars, counts, pcts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{c} 题 ({p})', ha='center', va='bottom', fontsize=9)
    ax.set_ylabel('考查题数 (共 110 题)')
    ax.set_title('Q 矩阵各维度考查分布', fontsize=13)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'q_matrix_distribution.png')
    plt.close()
    print(f'  [OK] q_matrix_distribution.png')


def chart_q_fusion():
    with open(ROOT / 'outputs' / 'q_matrix_fusion_summary.json') as f:
        data = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    labels = ['LLM 标定', '群体推断', '融合结果']
    vals = [data['llm_q_sum'], data['group_q_sum'], data['fused_q_sum']]
    diffs = [data['diff_llm_group'], data['diff_llm_fused']]
    bars = ax.bar(labels, vals, color=['#3498DB', '#2ECC71', '#9B59B6'], width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                str(v), ha='center', va='bottom', fontsize=11)
    ax.set_ylabel('维度标注数')
    ax.set_title(f'Q 矩阵融合对比\n(LLM vs 群体差异 {diffs[0]}, 融合仅改 {diffs[1]} 处)', fontsize=11)
    ax.grid(axis='y', alpha=0.3)

    ax = axes[1]
    hist = data['optimization_history']
    weights = [h['weight'] for h in hist]
    scores = [h['score'] for h in hist]
    ax.plot(weights, scores, 'bo-', lw=2, markersize=6)
    ax.axvline(x=0.7, color='red', linestyle='--', alpha=0.5, label='最优 LLM 权重=0.7')
    ax.set_xlabel('LLM 权重')
    ax.set_ylabel('融合得分')
    ax.set_title('二分法搜索最优融合权重', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    plt.suptitle(f'融合权重: LLM={data["fusion_weights"]["llm"]}, 群体={data["fusion_weights"]["group"]:.1f}',
                 fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'q_matrix_fusion.png')
    plt.close()
    print(f'  [OK] q_matrix_fusion.png')


def chart_bloom_relation_matrix():
    rel = np.load(ROOT / 'outputs' / 'bloom_relation_matrix.npy')
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(rel, vmin=0, vmax=1, cmap='YlOrRd')
    for i in range(6):
        for j in range(6):
            val = rel[i, j]
            color = 'white' if val > 0.6 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center', fontsize=10, color=color)
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(DIMS_CN, fontsize=10)
    ax.set_yticklabels(DIMS_CN, fontsize=10)
    ax.set_title('Bloom 维度关系矩阵\nP(目标维度=1 | 源维度=1)', fontsize=12)
    plt.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(OUTPUT / 'bloom_relation_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  [OK] bloom_relation_heatmap.png (已覆盖更新)')


if __name__ == '__main__':
    print('生成缺失图表...')
    chart_bootstrap_ci()
    chart_chain_ablation()
    chart_voting_consistency()
    chart_q_distribution()
    chart_q_fusion()
    chart_bloom_relation_matrix()
    print('\n全部完成!')
