"""
训练损失曲线可视化脚本
====================

读取 NeuralCDM 和 Conf-NeuralCDM 的训练损失数据，绘制对比图。

输入:
  outputs/neuralcdm_loss.csv
  outputs/conf_neuralcdm_loss.csv

输出:
  outputs/figures/training_loss.png (300 dpi)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_loss_data():
    neuralcdm_path = PROJECT_ROOT / 'outputs' / 'neuralcdm_loss.csv'
    conf_neuralcdm_path = PROJECT_ROOT / 'outputs' / 'conf_neuralcdm_loss.csv'
    
    neuralcdm_df = None
    conf_neuralcdm_df = None
    
    if neuralcdm_path.exists():
        neuralcdm_df = pd.read_csv(neuralcdm_path)
        print(f'加载 NeuralCDM 损失数据: {len(neuralcdm_df)} epochs')
    else:
        print(f'警告: {neuralcdm_path} 不存在')
    
    if conf_neuralcdm_path.exists():
        conf_neuralcdm_df = pd.read_csv(conf_neuralcdm_path)
        print(f'加载 Conf-NeuralCDM 损失数据: {len(conf_neuralcdm_df)} epochs')
    else:
        print(f'警告: {conf_neuralcdm_path} 不存在')
    
    return neuralcdm_df, conf_neuralcdm_df


def plot_training_curves(neuralcdm_df, conf_neuralcdm_df):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    
    if neuralcdm_df is not None:
        ax = axes[0]
        ax.plot(neuralcdm_df['epoch'], neuralcdm_df['train_loss'], 
                label='Train Loss', color='blue', linewidth=1.5)
        ax.plot(neuralcdm_df['epoch'], neuralcdm_df['val_loss'], 
                label='Val Loss', color='red', linewidth=1.5)
        
        final_train = neuralcdm_df['train_loss'].iloc[-1]
        final_val = neuralcdm_df['val_loss'].iloc[-1]
        ax.axhline(y=final_train, color='blue', linestyle='--', alpha=0.5)
        ax.axhline(y=final_val, color='red', linestyle='--', alpha=0.5)
        ax.text(0.98, 0.95, f'Final: train={final_train:.4f}, val={final_val:.4f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('NeuralCDM Training Curve')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    if conf_neuralcdm_df is not None:
        ax = axes[1]
        ax.plot(conf_neuralcdm_df['epoch'], conf_neuralcdm_df['train_loss'],
                label='Train Loss', color='blue', linewidth=1.5)
        ax.plot(conf_neuralcdm_df['epoch'], conf_neuralcdm_df['val_loss'],
                label='Val Loss', color='red', linewidth=1.5)
        
        if 'phase' in conf_neuralcdm_df.columns:
            p1_end = conf_neuralcdm_df[conf_neuralcdm_df['phase'] == 'P1']['epoch'].max()
            if pd.notna(p1_end):
                ax.axvline(x=p1_end, color='gray', linestyle=':', linewidth=1.5, label='Phase 1 End')
        
        final_train = conf_neuralcdm_df['train_loss'].iloc[-1]
        final_val = conf_neuralcdm_df['val_loss'].iloc[-1]
        ax.axhline(y=final_train, color='blue', linestyle='--', alpha=0.5)
        ax.axhline(y=final_val, color='red', linestyle='--', alpha=0.5)
        ax.text(0.98, 0.95, f'Final: train={final_train:.4f}, val={final_val:.4f}',
                transform=ax.transAxes, ha='right', va='top', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Conf-NeuralCDM Training Curve')
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = PROJECT_ROOT / 'outputs' / 'figures' / 'training_loss.png'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f'\n图像已保存至: {output_path}')
    plt.close()


def main():
    print('加载训练损失数据...')
    neuralcdm_df, conf_neuralcdm_df = load_loss_data()
    
    if neuralcdm_df is None and conf_neuralcdm_df is None:
        print('错误: 没有可用的损失数据')
        return
    
    print('\n绘制训练曲线...')
    plot_training_curves(neuralcdm_df, conf_neuralcdm_df)


if __name__ == '__main__':
    main()
