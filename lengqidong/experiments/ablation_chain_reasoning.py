"""
消融实验: 链式推理 vs 单层 Prompt 标注 Q 矩阵
================================================
对比三轮链式推理（A→B→C）与单层 Prompt 标注对诊断正确率的影响。

实验设计:
  - A0: 链式推理（基准，三轮投票）
  - A5: 单层 Prompt（仅 Round A）

评估指标:
  - Q 矩阵与真实 knowledge_tag 的匹配度
  - 认知诊断模型的属性分类准确率
  - 预测 RMSE
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cdm.wdina import em_train_weighted
from cdm.dina import em_train
from experiments.theta_recovery import (
    load_theta, load_item_params, load_responses,
    load_mastery_prob, compute_p_irt, compute_rmse
)

DEVICE = 'cpu'
RANDOM_SEED = 42
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']

np.random.seed(RANDOM_SEED)


def load_true_mastery() -> np.ndarray:
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv')
    return df[ATTR_NAMES].values


def load_items() -> list:
    items_path = PROJECT_ROOT / 'data' / 'raw' / 'items_110.jsonl'
    items = []
    with open(items_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    return items


def knowledge_tag_to_bloom_vector(knowledge_tag: str) -> np.ndarray:
    knowledge_tag_lower = knowledge_tag.lower() if knowledge_tag else ""
    
    vec = np.zeros(6, dtype=int)
    
    if any(kw in knowledge_tag_lower for kw in ['质点', '参考系', '时刻', '时间']):
        vec[0] = 1
        vec[1] = 1
    if any(kw in knowledge_tag_lower for kw in ['位移', '路程', '平均速度', '平均速率']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
    if any(kw in knowledge_tag_lower for kw in ['速度', '加速度', '匀速', '匀变速']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
    if any(kw in knowledge_tag_lower for kw in ['v-t', 'x-t', 'a-t', '图像']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
    if any(kw in knowledge_tag_lower for kw in ['追及', '相遇', '避碰', '接力']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
        vec[3] = 1
    if any(kw in knowledge_tag_lower for kw in ['自由落体', '竖直上抛']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
    if any(kw in knowledge_tag_lower for kw in ['刹车', '临界', '极值']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
        vec[3] = 1
    if any(kw in knowledge_tag_lower for kw in ['实验', '测量', '探究']):
        vec[0] = 1
        vec[1] = 1
        vec[2] = 1
        vec[5] = 1
    if any(kw in knowledge_tag_lower for kw in ['评价', '判断', '比较']):
        vec[4] = 1
    if any(kw in knowledge_tag_lower for kw in ['设计', '提出', '创新']):
        vec[5] = 1
    
    if vec.sum() == 0:
        vec[:3] = 1
    
    return vec


def build_ground_truth_q_matrix(items: list) -> np.ndarray:
    n = len(items)
    Q_gt = np.zeros((n, 6), dtype=int)
    for i, item in enumerate(items):
        tag = item.get('knowledge_tag', '')
        Q_gt[i] = knowledge_tag_to_bloom_vector(tag)
    return Q_gt


def compute_q_matrix_accuracy(Q_pred: np.ndarray, Q_gt: np.ndarray) -> dict:
    match_per_item = (Q_pred == Q_gt).all(axis=1).astype(float)
    item_acc = match_per_item.mean()
    
    attr_acc = (Q_pred == Q_gt).mean(axis=0)
    avg_attr_acc = attr_acc.mean()
    
    precision_per_attr = []
    recall_per_attr = []
    for j in range(6):
        tp = ((Q_pred[:, j] == 1) & (Q_gt[:, j] == 1)).sum()
        fp = ((Q_pred[:, j] == 1) & (Q_gt[:, j] == 0)).sum()
        fn = ((Q_pred[:, j] == 0) & (Q_gt[:, j] == 1)).sum()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision_per_attr.append(prec)
        recall_per_attr.append(rec)
    
    return {
        'item_acc': item_acc,
        'attr_acc': attr_acc.tolist(),
        'avg_attr_acc': avg_attr_acc,
        'precision': precision_per_attr,
        'recall': recall_per_attr,
    }


def run_diagnosis_with_q(Q: np.ndarray, Q_soft: np.ndarray, R: np.ndarray,
                         true_mastery: np.ndarray) -> dict:
    N, J = R.shape
    K = Q.shape[1]
    
    theta = load_theta()
    a, b, c = load_item_params()
    P_irt = compute_p_irt(theta, a, b, c)
    
    s, g, pi, mastery_prob = em_train_weighted(R, Q, Q_soft, K)
    
    mastery_bin = (mastery_prob >= 0.5).astype(int)
    attr_acc = float((mastery_bin == true_mastery).mean())
    
    from experiments.theta_recovery import compute_p_pred_wdina
    P_pred = compute_p_pred_wdina(R, Q, Q_soft, mastery_prob, s, g)
    rmse = compute_rmse(P_pred, P_irt)
    
    return {
        'attr_acc': attr_acc,
        'rmse': rmse,
        'mastery_prob': mastery_prob,
    }


def main():
    print("=" * 60)
    print("  消融实验: 链式推理 vs 单层 Prompt")
    print("=" * 60)
    
    items = load_items()
    Q_gt = build_ground_truth_q_matrix(items)
    print(f"  加载 {len(items)} 道题，构建真实 Q 矩阵: {Q_gt.shape}")
    
    R, _ = load_responses()
    true_mastery = load_true_mastery()
    print(f"  作答矩阵: {R.shape}, 真实掌握: {true_mastery.shape}")
    
    Q_chain = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft_chain = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)
    
    print("\n[A0] 链式推理 Q 矩阵评估...")
    chain_q_metrics = compute_q_matrix_accuracy(Q_chain.astype(int), Q_gt)
    print(f"  题目匹配率: {chain_q_metrics['item_acc']:.4f}")
    print(f"  属性准确率: {chain_q_metrics['avg_attr_acc']:.4f}")
    
    print("\n[A0] 链式推理诊断评估...")
    chain_diag = run_diagnosis_with_q(Q_chain, Q_soft_chain, R, true_mastery)
    print(f"  属性分类准确率: {chain_diag['attr_acc']:.4f}")
    print(f"  RMSE: {chain_diag['rmse']:.4f}")
    
    print("\n" + "=" * 60)
    print("  [A5] 单层 Prompt Q 矩阵需要重新生成...")
    print("  请运行: python -m simulation.q_matrix.builder_single_prompt")
    print("=" * 60)
    
    single_prompt_path = PROJECT_ROOT / 'outputs' / 'q_matrix_single_prompt.npy'
    single_soft_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_single_prompt.npy'
    
    if single_prompt_path.exists() and single_soft_path.exists():
        Q_single = np.load(single_prompt_path).astype(np.float32)
        Q_soft_single = np.load(single_soft_path).astype(np.float32)
        
        print("\n[A5] 单层 Prompt Q 矩阵评估...")
        single_q_metrics = compute_q_matrix_accuracy(Q_single.astype(int), Q_gt)
        print(f"  题目匹配率: {single_q_metrics['item_acc']:.4f}")
        print(f"  属性准确率: {single_q_metrics['avg_attr_acc']:.4f}")
        
        print("\n[A5] 单层 Prompt 诊断评估...")
        single_diag = run_diagnosis_with_q(Q_single, Q_soft_single, R, true_mastery)
        print(f"  属性分类准确率: {single_diag['attr_acc']:.4f}")
        print(f"  RMSE: {single_diag['rmse']:.4f}")
        
        print("\n" + "=" * 60)
        print("  对比汇总")
        print("=" * 60)
        print(f"  {'方法':<20s} {'Q匹配率':<12s} {'Q属性ACC':<12s} {'诊断ACC':<12s} {'RMSE':<10s}")
        print("-" * 66)
        print(f"  {'链式推理(A0)':<18s} {chain_q_metrics['item_acc']:<12.4f} "
              f"{chain_q_metrics['avg_attr_acc']:<12.4f} {chain_diag['attr_acc']:<12.4f} "
              f"{chain_diag['rmse']:<10.4f}")
        print(f"  {'单层Prompt(A5)':<18s} {single_q_metrics['item_acc']:<12.4f} "
              f"{single_q_metrics['avg_attr_acc']:<12.4f} {single_diag['attr_acc']:<12.4f} "
              f"{single_diag['rmse']:<10.4f}")
        
        delta_q_item = single_q_metrics['item_acc'] - chain_q_metrics['item_acc']
        delta_q_attr = single_q_metrics['avg_attr_acc'] - chain_q_metrics['avg_attr_acc']
        delta_diag = single_diag['attr_acc'] - chain_diag['attr_acc']
        delta_rmse = single_diag['rmse'] - chain_diag['rmse']
        
        print(f"\n  链式推理提升:")
        print(f"    Q矩阵题目匹配率: +{delta_q_item*100:.2f}%")
        print(f"    Q矩阵属性准确率: +{delta_q_attr*100:.2f}%")
        print(f"    诊断属性准确率:   +{delta_diag*100:.2f}%")
        print(f"    RMSE 降低:        {delta_rmse:.4f} (越低越好)")
        
        results = [
            {
                'condition': 'A0',
                'method': '链式推理',
                'q_item_acc': chain_q_metrics['item_acc'],
                'q_attr_acc': chain_q_metrics['avg_attr_acc'],
                'diag_attr_acc': chain_diag['attr_acc'],
                'rmse': chain_diag['rmse'],
            },
            {
                'condition': 'A5',
                'method': '单层Prompt',
                'q_item_acc': single_q_metrics['item_acc'],
                'q_attr_acc': single_q_metrics['avg_attr_acc'],
                'diag_attr_acc': single_diag['attr_acc'],
                'rmse': single_diag['rmse'],
            },
        ]
        
        df = pd.DataFrame(results)
        csv_path = PROJECT_ROOT / 'outputs' / 'ablation_chain_reasoning.csv'
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"\n  已保存结果 → {csv_path}")
    else:
        print("\n  [提示] 单层 Prompt Q 矩阵文件不存在，跳过对比")
    
    print("\n消融实验完成")


if __name__ == '__main__':
    main()
