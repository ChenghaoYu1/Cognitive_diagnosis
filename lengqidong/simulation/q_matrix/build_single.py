
import json
import sys
import time
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

sys.path.insert(0, str(PROJECT_ROOT))

from simulation.q_matrix.builder import single_prompt_for_q_vector, rule_based_label, BLOOM_ATTRS

CHECKPOINT_PATH = PROJECT_ROOT / 'outputs' / 'q_matrix_single_checkpoint.npz'

def load_checkpoint():
    if CHECKPOINT_PATH.exists():
        data = np.load(str(CHECKPOINT_PATH))
        return data['q_matrix'], data['soft_weights'], data['conf_matrix'], int(data['start_idx'])
    return None, None, None, 0

def save_checkpoint(q_matrix, soft_weights, conf_matrix, start_idx):
    np.savez(str(CHECKPOINT_PATH), q_matrix=q_matrix, soft_weights=soft_weights, conf_matrix=conf_matrix, start_idx=start_idx)

def main():
    print('=' * 60)
    print('  单层Prompt Q矩阵构建')
    print('=' * 60)
    
    items_path = PROJECT_ROOT / 'data' / 'raw' / 'items_110.jsonl'
    questions = []
    with open(items_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))
    
    n = len(questions)
    print(f'  共 {n} 道题')
    
    q_matrix, soft_weights, conf_matrix, start_idx = load_checkpoint()
    
    if q_matrix is None:
        q_matrix = np.zeros((n, 6), dtype=int)
        soft_weights = np.zeros((n, 6), dtype=float)
        conf_matrix = np.zeros((n, 6), dtype=float)
        start_idx = 0
    
    if start_idx > 0:
        print(f'  从断点继续: 第 {start_idx + 1} 道题')
    
    for i in range(start_idx, n):
        q = questions[i]
        item_id = q.get('id', f'item_{i}')
        
        print(f'  [{i+1}/{n}] {item_id}', end='', flush=True)
        t0 = time.time()
        
        try:
            q_vec, attr_conf, evidence = single_prompt_for_q_vector(q)
            q_matrix[i] = q_vec
            conf_matrix[i] = attr_conf
            soft_weights[i] = np.where(q_vec == 1, attr_conf, 0.1 * (1 - attr_conf))
            elapsed = time.time() - t0
            print(f' -> {q_vec} ({elapsed:.1f}s)')
        except Exception as e:
            print(f' -> 失败: {str(e)[:50]}')
            q_vec, conf = rule_based_label(q)
            q_matrix[i] = q_vec
            conf_matrix[i] = np.full(6, conf)
            soft_weights[i] = np.where(q_vec == 1, conf, 0.1 * (1 - conf))
        
        if (i + 1) % 10 == 0:
            save_checkpoint(q_matrix, soft_weights, conf_matrix, i + 1)
            print(f'      [断点已保存]')
    
    output_dir = PROJECT_ROOT / 'outputs'
    np.save(output_dir / 'q_matrix_single_prompt.npy', q_matrix)
    np.save(output_dir / 'q_soft_weights_single_prompt.npy', soft_weights)
    np.save(output_dir / 'q_conf_single_prompt.npy', conf_matrix)
    
    if CHECKPOINT_PATH.exists():
        CHECKPOINT_PATH.unlink()
    
    print(f'\n  Q矩阵统计:')
    print(f'    每题平均属性数: {q_matrix.sum(axis=1).mean():.2f}')
    for j, attr in enumerate(BLOOM_ATTRS):
        count = q_matrix[:, j].sum()
        print(f'    {attr}: {count} ({count/n*100:.1f}%)')
    print('\n完成!')

if __name__ == '__main__':
    main()
