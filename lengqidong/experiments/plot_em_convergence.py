"""
EM 收敛曲线可视化脚本
====================

读取 DINA、wDINA、G-DINA 的对数似然数据，绘制收敛曲线对比图。

输入:
  outputs/dina_loglik.csv
  outputs/wdina_loglik.csv
  outputs/gdina_loglik.csv

输出:
  outputs/figures/em_convergence.png (300 dpi)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_loglik_data():
    dina_path = PROJECT_ROOT / 'outputs' / 'dina_loglik.csv'
    wdina_path = PROJECT_ROOT / 'outputs' / 'wdina_loglik.csv'
    gdina_path = PROJECT_ROOT / 'outputs' / 'gdina_loglik.csv'
    
    dina_df = None
    wdina_df = None
    gdina_df = None
    
    if dina_path.exists():
        dina_df = pd.read_csv(dina_path)
        print(f'加载 DINA 对数似然: {len(dina_df)} iterations')
    
    if wdina_path.exists():
        wdina_df = pd.read_csv(wdina_path)
        print(f'加载 wDINA 对数似然: {len(wdina_df)} iterations')
    
    if gdina_path.exists():
        gdina_df = pd.read_csv(gdina_path)
        print(f'加载 G-DINA 对数似然: {len(gdina_df)} iterations')
    
    return dina_df, wdina_df, gdina_df


def find_convergence_point(df):
    """找到收敛点（对数似然变化小于阈值的迭代）"""
    if df is None or len(df) < 2:
        return None
    
    loglik = df['log_likelihood'].values
    for i in range(1, len(loglik)):
        diff = abs(loglik[i] - loglik[i-1])
        if diff < 1e-4:
            return i + 1
    return len(loglik)


def plot_em_convergence(dina_df, wdina_df, gdina_df):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = {'DINA': 'blue', 'wDINA': 'green', 'G-DINA': 'red'}
    
    convergence_points = {}
    
    if dina_df is not None:
        ax.plot(dina_df['iteration'], dina_df['log_likelihood'],
                label='DINA', color=colors['DINA'], linewidth=1.5)
        conv = find_convergence_point(dina_df)
        if conv:
            convergence_points['DINA'] = conv
            ax.scatter(conv, dina_df['log_likelihood'].iloc[conv-1],
                       color=colors['DINA'], marker='o', s=100, zorder=5)
            ax.annotate(f'DINA收敛@{conv}',
                        (conv, dina_df['log_likelihood'].iloc[conv-1]),
                        textcoords="offset points", xytext=(10, 10),
                        fontsize=9, color=colors['DINA'])
    
    if wdina_df is not None:
        ax.plot(wdina_df['iteration'], wdina_df['log_likelihood'],
                label='wDINA', color=colors['wDINA'], linewidth=1.5)
        conv = find_convergence_point(wdina_df)
        if conv:
            convergence_points['wDINA'] = conv
            ax.scatter(conv, wdina_df['log_likelihood'].iloc[conv-1],
                       color=colors['wDINA'], marker='o', s=100, zorder=5)
            ax.annotate(f'wDINA收敛@{conv}',
                        (conv, wdina_df['log_likelihood'].iloc[conv-1]),
                        textcoords="offset points", xytext=(10, -15),
                        fontsize=9, color=colors['wDINA'])
    
    if gdina_df is not None:
        ax.plot(gdina_df['iteration'], gdina_df['log_likelihood'],
                label='G-DINA', color=colors['G-DINA'], linewidth=1.5)
        conv = find_convergence_point(gdina_df)
        if conv:
            convergence_points['G-DINA'] = conv
            ax.scatter(conv, gdina_df['log_likelihood'].iloc[conv-1],
                       color=colors['G-DINA'], marker='o', s=100, zorder=5)
            ax.annotate(f'G-DINA收敛@{conv}',
                        (conv, gdina_df['log_likelihood'].iloc[conv-1]),
                        textcoords="offset points", xytext=(10, 10),
                        fontsize=9, color=colors['G-DINA'])
    
    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Log Likelihood', fontsize=12)
    ax.set_title('EM Algorithm Convergence Comparison', fontsize=14)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    if dina_df is not None or wdina_df is not None or gdina_df is not None:
        final_loglik = []
        labels = []
        if dina_df is not None:
            final_loglik.append(dina_df['log_likelihood'].iloc[-1])
            labels.append('DINA')
        if wdina_df is not None:
            final_loglik.append(wdina_df['log_likelihood'].iloc[-1])
            labels.append('wDINA')
        if gdina_df is not None:
            final_loglik.append(gdina_df['log_likelihood'].iloc[-1])
            labels.append('G-DINA')
        
        text = 'Final Log Likelihood:\n'
        for lbl, val in zip(labels, final_loglik):
            text += f'  {lbl}: {val:.2f}\n'
        ax.text(0.02, 0.98, text, transform=ax.transAxes,
                fontsize=9, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    output_path = PROJECT_ROOT / 'outputs' / 'figures' / 'em_convergence.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'\n图像已保存至: {output_path}')
    
    if convergence_points:
        print('\n收敛点:')
        for model, point in convergence_points.items():
            print(f'  {model}: iteration {point}')
    
    plt.close()


def main():
    print('加载对数似然数据...')
    dina_df, wdina_df, gdina_df = load_loglik_data()
    
    if dina_df is None and wdina_df is None and gdina_df is None:
        print('错误: 没有可用的对数似然数据')
        return
    
    print('\n绘制 EM 收敛曲线...')
    plot_em_convergence(dina_df, wdina_df, gdina_df)


if __name__ == '__main__':
    main()