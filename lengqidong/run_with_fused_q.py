"""
使用融合后的 Q 矩阵重新运行模型训练和评估
==========================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path
import subprocess

def get_project_root() -> Path:
    return Path(__file__).resolve().parent


def main():
    project_root = get_project_root()
    
    fused_q_path = project_root / 'outputs' / 'fused_q_matrix_binary.npy'
    original_q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    backup_q_path = project_root / 'outputs' / 'q_matrix_110_llm_backup.npy'
    
    print(f"项目根目录: {project_root}")
    print(f"检查路径: {fused_q_path}")
    print(f"文件存在: {fused_q_path.exists()}")
    
    if not fused_q_path.exists():
        print("错误: 融合Q矩阵不存在，请先运行 cdm/personal_q_matrix.py")
        return
    
    print("=" * 60)
    print("使用融合后的 Q 矩阵重新训练模型")
    print("=" * 60)
    
    fused_q = np.load(fused_q_path)
    original_q = np.load(original_q_path)
    
    print(f"\n融合Q矩阵: {fused_q.sum()} 个维度标注")
    print(f"原始Q矩阵: {original_q.sum()} 个维度标注")
    print(f"差异: {np.sum(fused_q != original_q)} 个元素不同")
    
    np.save(backup_q_path, original_q)
    print(f"\n已备份原始Q矩阵 -> {backup_q_path}")
    
    np.save(original_q_path, fused_q)
    print(f"已将融合Q矩阵复制为 q_matrix_110.npy")
    
    print("\n" + "=" * 60)
    print("重新训练模型...")
    print("=" * 60)
    
    models = [
        ("DINA", "cdm/dina.py"),
        ("G-DINA", "cdm/gdina.py"),
        ("NeuralCDM", "cdm/neural_cdm.py"),
        ("wDINA", "cdm/wdina.py"),
        ("Conf-NeuralCDM", "cdm/conf_neural_cdm.py"),
    ]
    
    for name, script in models:
        print(f"\n训练 {name}...")
        try:
            subprocess.run([sys.executable, str(project_root / script)], 
                          cwd=str(project_root), check=True)
        except subprocess.CalledProcessError as e:
            print(f"  {name} 训练失败: {e}")
    
    print("\n" + "=" * 60)
    print("运行模型对比...")
    print("=" * 60)
    
    subprocess.run([sys.executable, str(project_root / 'experiments/benchmark.py')],
                   cwd=str(project_root), check=True)
    
    print("\n" + "=" * 60)
    print("完成!")
    print("=" * 60)

if __name__ == '__main__':
    main()
