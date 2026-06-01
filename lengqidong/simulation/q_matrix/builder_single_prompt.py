"""
单层 Prompt Q 矩阵构建脚本（消融实验用）
=========================================
仅使用 PROMPT_A 进行一次标注，不进行多轮推理。
用于消融实验对比链式推理 vs 单层 Prompt 的效果。

支持断点续传：如果已有部分结果，从上次中断处继续。
"""

import json
import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from simulation.q_matrix.builder import (
    single_prompt_for_q_vector, rule_based_label,
    BLOOM_ATTRS
)


def main():
    print("=" * 60)
    print("  单层 Prompt Q 矩阵构建（消融实验 A5）")
    print("=" * 60)
    
    items_path = PROJECT_ROOT / 'data' / 'raw' / 'items_110.jsonl'
    print(f"  加载题目: {items_path}")
    
    questions = []
    with open(items_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    n = len(questions)
    print(f"  共 {n} 道题")
    
    output_dir = PROJECT_ROOT / 'outputs'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_path = output_dir / 'q_matrix_single_prompt_checkpoint.npz'
    
    start_idx = 0
    if checkpoint_path.exists():
        print(f"  发现断点文件，加载中...")
        checkpoint = np.load(str(checkpoint_path))
        q_matrix = checkpoint['q_matrix']
        soft_weights = checkpoint['soft_weights']
        conf_matrix = checkpoint['conf_matrix']
        start_idx = int(checkpoint['start_idx'])
        print(f"  从第 {start_idx + 1} 道题继续")
    else:
        q_matrix = np.zeros((n, 6), dtype=int)
        soft_weights = np.zeros((n, 6), dtype=float)
        conf_matrix = np.zeros((n, 6), dtype=float)
    
    for i in range(start_idx, n):
        q = questions[i]
        item_id = q.get('id', f'item_{i}')
        
        print(f"  [{i+1}/{n}] 处理: {item_id}")
        
        try:
            q_vec, attr_conf, evidence = single_prompt_for_q_vector(q)
            q_matrix[i] = q_vec
            conf_matrix[i] = attr_conf
            soft_weights[i] = np.where(
                q_vec == 1,
                attr_conf,
                0.1 * (1 - attr_conf)
            )
            print(f"      标注: {q_vec} | 置信度: {attr_conf.mean():.2f}")
        except Exception as e:
            print(f"      标注失败: {e}")
            q_vec, conf = rule_based_label(q)
            q_matrix[i] = q_vec
            conf_matrix[i] = np.full(6, conf)
            soft_weights[i] = np.where(
                q_vec == 1,
                conf,
                0.1 * (1 - conf)
            )
        
        if (i + 1) % 10 == 0:
            np.savez(str(checkpoint_path),
                     q_matrix=q_matrix,
                     soft_weights=soft_weights,
                     conf_matrix=conf_matrix,
                     start_idx=i + 1)
            print(f"      [断点保存]")
    
    np.save(output_dir / 'q_matrix_single_prompt.npy', q_matrix)
    np.save(output_dir / 'q_soft_weights_single_prompt.npy', soft_weights)
    np.save(output_dir / 'q_conf_single_prompt.npy', conf_matrix)
    
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    
    print(f"\n  保存 Q 矩阵: {output_dir / 'q_matrix_single_prompt.npy'}")
    print(f"  保存软权重: {output_dir / 'q_soft_weights_single_prompt.npy'}")
    print(f"  软权重范围: [{soft_weights.min():.3f}, {soft_weights.max():.3f}]")
    
    print("\n统计信息:")
    for j, attr in enumerate(BLOOM_ATTRS):
        count = q_matrix[:, j].sum()
        print(f"  {attr}: {count} ({count/n*100:.1f}%)")
    
    print("\n完成!")


if __name__ == '__main__':
    main()
