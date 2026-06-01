"""
个人 Q 矩阵可视化分析
====================
展示:
  1. 维度关系热力图
  2. 个人 Q 矩阵示例
  3. 群体 Q 矩阵 vs LLM Q 矩阵对比
  4. 融合结果可视化
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False

from cdm.personal_q_matrix import (
    BLOOM_ATTRS, 
    BLOOM_ATTRS_CN, 
    get_project_root
)


def plot_relation_heatmap(relation_matrix: np.ndarray, output_path: Path):
    """绘制维度关系热力图"""
    plt.figure(figsize=(10, 8))
    
    im = plt.imshow(relation_matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    
    plt.colorbar(im, label='P(目标维度=1 | 源维度=1)')
    
    plt.xticks(range(6), BLOOM_ATTRS_CN, rotation=45, ha='right')
    plt.yticks(range(6), BLOOM_ATTRS_CN)
    
    for i in range(6):
        for j in range(6):
            text_color = 'white' if relation_matrix[i, j] < 0.5 else 'black'
            plt.text(j, i, f'{relation_matrix[i, j]:.2f}', 
                    ha='center', va='center', color=text_color, fontsize=10)
    
    plt.title('Bloom维度关系矩阵\nP(列维度=1 | 行维度=1)', fontsize=14)
    plt.xlabel('目标维度', fontsize=12)
    plt.ylabel('源维度', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  已保存维度关系热力图: {output_path}")


def plot_personal_q_example(personal_Q: np.ndarray, student_responses: np.ndarray, 
                            student_idx: int, output_path: Path):
    """绘制单个学生的个人 Q 矩阵示例"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    correct_items = np.where(student_responses == 1)[0]
    wrong_items = np.where(student_responses == 0)[0]
    
    if len(correct_items) > 0:
        correct_contrib = personal_Q[correct_items]
        mean_correct = correct_contrib.mean(axis=0)
        
        colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in mean_correct]
        axes[0].bar(BLOOM_ATTRS_CN, mean_correct, color=colors)
        axes[0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[0].set_title(f'学生 {student_idx}: 答对题目\n(n={len(correct_items)})', fontsize=12)
        axes[0].set_ylabel('平均贡献值', fontsize=10)
        axes[0].tick_params(axis='x', rotation=45)
    
    if len(wrong_items) > 0:
        wrong_contrib = personal_Q[wrong_items]
        mean_wrong = wrong_contrib.mean(axis=0)
        
        colors = ['#2ecc71' if v >= 0 else '#e74c3c' for v in mean_wrong]
        axes[1].bar(BLOOM_ATTRS_CN, mean_wrong, color=colors)
        axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1].set_title(f'学生 {student_idx}: 答错题目\n(n={len(wrong_items)})', fontsize=12)
        axes[1].set_ylabel('平均贡献值', fontsize=10)
        axes[1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  已保存个人 Q 矩阵示例: {output_path}")


def plot_q_matrix_comparison(llm_Q: np.ndarray, group_Q: np.ndarray, 
                             fused_Q: np.ndarray, output_path: Path):
    """绘制 Q 矩阵对比图"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    im0 = axes[0].imshow(llm_Q.T, cmap='Blues', aspect='auto')
    axes[0].set_title(f'LLM标定Q矩阵\n(共{llm_Q.sum():.0f}个标注)', fontsize=12)
    axes[0].set_xlabel('题目编号', fontsize=10)
    axes[0].set_ylabel('维度', fontsize=10)
    axes[0].set_yticks(range(6))
    axes[0].set_yticklabels(BLOOM_ATTRS_CN)
    plt.colorbar(im0, ax=axes[0])
    
    im1 = axes[1].imshow(group_Q.T, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)
    axes[1].set_title(f'群体推断Q矩阵\n(共{group_Q.sum():.0f}个标注)', fontsize=12)
    axes[1].set_xlabel('题目编号', fontsize=10)
    axes[1].set_ylabel('维度', fontsize=10)
    axes[1].set_yticks(range(6))
    axes[1].set_yticklabels(BLOOM_ATTRS_CN)
    plt.colorbar(im1, ax=axes[1])
    
    im2 = axes[2].imshow(fused_Q.T, cmap='Purples', aspect='auto', vmin=0, vmax=1)
    axes[2].set_title(f'融合Q矩阵\n(共{fused_Q.sum():.0f}个标注)', fontsize=12)
    axes[2].set_xlabel('题目编号', fontsize=10)
    axes[2].set_ylabel('维度', fontsize=10)
    axes[2].set_yticks(range(6))
    axes[2].set_yticklabels(BLOOM_ATTRS_CN)
    plt.colorbar(im2, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  已保存 Q 矩阵对比图: {output_path}")


def plot_dimension_distribution(llm_Q: np.ndarray, group_Q: np.ndarray, 
                                fused_Q: np.ndarray, output_path: Path):
    """绘制各维度的分布对比"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(6)
    width = 0.25
    
    llm_counts = llm_Q.sum(axis=0)
    group_counts = (group_Q >= 0.5).sum(axis=0)
    fused_counts = (fused_Q >= 0.5).sum(axis=0)
    
    bars1 = ax.bar(x - width, llm_counts, width, label='LLM标定', color='#3498db')
    bars2 = ax.bar(x, group_counts, width, label='群体推断', color='#2ecc71')
    bars3 = ax.bar(x + width, fused_counts, width, label='融合结果', color='#9b59b6')
    
    ax.set_xlabel('维度', fontsize=12)
    ax.set_ylabel('题目数量', fontsize=12)
    ax.set_title('各维度标注数量对比', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(BLOOM_ATTRS_CN)
    ax.legend()
    
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{int(height)}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  已保存维度分布对比图: {output_path}")


def plot_difference_analysis(llm_Q: np.ndarray, group_Q: np.ndarray, 
                             fused_Q: np.ndarray, output_path: Path):
    """绘制差异分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    llm_binary = llm_Q
    group_binary = (group_Q >= 0.5).astype(int)
    fused_binary = (fused_Q >= 0.5).astype(int)
    
    diff_llm_group = llm_binary - group_binary
    diff_llm_fused = llm_binary - fused_binary
    
    added = np.sum(diff_llm_group == -1)
    removed = np.sum(diff_llm_group == 1)
    same = np.sum(diff_llm_group == 0)
    
    labels = ['群体新增', '群体删除', '相同']
    sizes = [added, removed, same]
    colors = ['#2ecc71', '#e74c3c', '#95a5a6']
    
    axes[0].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    axes[0].set_title('LLM标定 vs 群体推断', fontsize=12)
    
    added = np.sum(diff_llm_fused == -1)
    removed = np.sum(diff_llm_fused == 1)
    same = np.sum(diff_llm_fused == 0)
    
    sizes = [added, removed, same]
    
    axes[1].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    axes[1].set_title('LLM标定 vs 融合结果', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  已保存差异分析图: {output_path}")


def main():
    """运行所有可视化"""
    
    print("=" * 70)
    print("个人 Q 矩阵可视化分析")
    print("=" * 70)
    
    project_root = get_project_root()
    output_dir = project_root / 'outputs' / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n[步骤 1] 加载数据...")
    relation_matrix = np.load(project_root / 'outputs' / 'bloom_relation_matrix.npy')
    personal_Q_all = np.load(project_root / 'outputs' / 'personal_q_matrices.npy')
    group_Q = np.load(project_root / 'outputs' / 'group_q_matrix.npy')
    fused_Q = np.load(project_root / 'outputs' / 'fused_q_matrix_continuous.npy')
    llm_Q = np.load(project_root / 'outputs' / 'q_matrix_110.npy')
    
    resp_df = pd.read_csv(project_root / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses = resp_df[item_ids].values
    
    print("\n[步骤 2] 生成可视化图表...")
    
    plot_relation_heatmap(relation_matrix, output_dir / 'bloom_relation_heatmap.png')
    
    plot_personal_q_example(
        personal_Q_all[0], responses[0], 0,
        output_dir / 'personal_q_example_student0.png'
    )
    
    plot_q_matrix_comparison(llm_Q, group_Q, fused_Q, output_dir / 'q_matrix_comparison.png')
    
    plot_dimension_distribution(llm_Q, group_Q, fused_Q, output_dir / 'dimension_distribution.png')
    
    plot_difference_analysis(llm_Q, group_Q, fused_Q, output_dir / 'difference_analysis.png')
    
    print("\n" + "=" * 70)
    print("可视化完成!")
    print(f"图表保存位置: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
