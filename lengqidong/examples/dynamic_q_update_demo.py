"""
动态 Q 矩阵更新示例
==================
演示场景:
  某学生在"创造"维度答对一道题后，系统如何根据推断出的六维度关系
  自动给该题目标注其他相关维度

核心流程:
  1. 加载已训练的模型和维度关系
  2. 模拟学生作答场景
  3. 动态更新题目的 Q 向量
  4. 保存更新后的 Q 矩阵
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
from pathlib import Path
import json
from typing import Dict, List, Tuple

from cdm.bloom_relation_inference import (
    BloomRelationInferrer, 
    DynamicQMatrixUpdater,
    BLOOM_ATTRS,
    BLOOM_ATTRS_CN,
    N_ATTRS,
    get_project_root
)


def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """加载必要的数据"""
    project_root = get_project_root()
    
    mastery_path = project_root / 'outputs' / 'neuralcdm_mastery_prob.csv'
    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    
    mastery_df = pd.read_csv(mastery_path)
    mastery = mastery_df[BLOOM_ATTRS].values
    
    resp_df = pd.read_csv(resp_path)
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses = resp_df[item_ids].values
    
    Q = np.load(q_path)
    
    return mastery, responses, Q, item_ids


def scenario_student_answers_creation_item():
    """场景: 学生答对创造维度题目后的 Q 矩阵更新"""
    
    print("=" * 70)
    print("场景演示: 学生答对创造维度题目后的动态 Q 矩阵更新")
    print("=" * 70)
    
    mastery, responses, Q, item_ids = load_data()
    
    inferrer = BloomRelationInferrer(
        alpha_prior=2.0,
        beta_prior=2.0,
        min_samples=5,
        confidence_threshold=0.55
    )
    
    print("\n[步骤 1] 推断 Bloom 六维度关系...")
    relation_matrix = inferrer.infer_relations(mastery, responses, Q)
    
    print("\n维度关系矩阵摘要:")
    for i, attr in enumerate(BLOOM_ATTRS):
        related_attrs = []
        for j in range(N_ATTRS):
            if i != j and relation_matrix[i, j] > 0.6:
                related_attrs.append(f"{BLOOM_ATTRS_CN[j]}({relation_matrix[i, j]:.2f})")
        if related_attrs:
            print(f"  {BLOOM_ATTRS_CN[i]} → {', '.join(related_attrs)}")
    
    print("\n[步骤 2] 找一个创造维度掌握度高的学生...")
    high_create_idx = np.argmax(mastery[:, 5])
    student_mastery = mastery[high_create_idx]
    
    print(f"\n学生 {high_create_idx} 的掌握度:")
    for i, (attr, attr_cn) in enumerate(zip(BLOOM_ATTRS, BLOOM_ATTRS_CN)):
        status = "[已掌握]" if student_mastery[i] >= 0.5 else "[未掌握]"
        print(f"  {attr_cn}: {student_mastery[i]:.3f} {status}")
    
    print("\n[步骤 3] 找一道创造维度的题目...")
    create_items = np.where(Q[:, 5] == 1)[0]
    
    if len(create_items) == 0:
        print("  未找到创造维度题目，使用模拟题目...")
        example_item_idx = 0
        example_q = np.array([0, 0, 0, 0, 0, 1])
    else:
        example_item_idx = create_items[0]
        example_q = Q[example_item_idx]
    
    print(f"\n题目 {example_item_idx} 的原始 Q 向量:")
    for i, (q_val, attr_cn) in enumerate(zip(example_q, BLOOM_ATTRS_CN)):
        status = "[Y]" if q_val == 1 else "[N]"
        print(f"  {status} {attr_cn}")
    
    print("\n[步骤 4] 模拟学生答对该题...")
    print(f"  学生在创造维度的掌握度: {student_mastery[5]:.3f}")
    print(f"  假设学生答对了这道题")
    
    updated_q, update_info = inferrer.update_q_vector(
        example_q, 5, student_mastery[5], correct=True
    )
    
    print(f"\n更新后的 Q 向量:")
    for i, (q_val, attr_cn) in enumerate(zip(updated_q, BLOOM_ATTRS_CN)):
        old_val = example_q[i]
        if old_val != q_val:
            print(f"  [Y] {attr_cn} [新增] (原: [N] -> 新: [Y])")
        else:
            status = "[Y]" if q_val == 1 else "[N]"
            print(f"  {status} {attr_cn}")
    
    if update_info['updates']:
        print(f"\n更新详情:")
        for update in update_info['updates']:
            print(f"  - 维度 {update['attr']}: 置信度 {update['confidence']:.3f}")
            print(f"    原因: {update['reason']}")
    else:
        print("\n  无需更新（所有相关维度已标注）")
    
    return updated_q, update_info


def scenario_batch_update_with_responses():
    """场景: 基于所有学生作答批量更新 Q 矩阵"""
    
    print("\n" + "=" * 70)
    print("场景演示: 基于所有学生作答批量更新 Q 矩阵")
    print("=" * 70)
    
    mastery, responses, Q, item_ids = load_data()
    
    inferrer = BloomRelationInferrer(
        alpha_prior=2.0,
        beta_prior=2.0,
        min_samples=5,
        confidence_threshold=0.55
    )
    
    print("\n[步骤 1] 推断维度关系...")
    relation_matrix = inferrer.infer_relations(mastery, responses, Q)
    
    updater = DynamicQMatrixUpdater(inferrer, update_threshold=0.5)
    
    print("\n[步骤 2] 批量更新 Q 矩阵...")
    updated_Q, summary = updater.batch_update_q_matrix(Q, mastery, responses)
    
    print(f"\n更新统计:")
    print(f"  总更新次数: {summary['total_updates']}")
    print(f"  更新率: {summary['update_rate']:.2%}")
    print(f"\n各维度更新次数:")
    for attr, count in summary['attr_update_counts'].items():
        print(f"  {attr}: {count}")
    
    diff_count = np.sum(Q != updated_Q)
    print(f"\nQ 矩阵变化:")
    print(f"  原始 Q 矩阵中 1 的数量: {Q.sum()}")
    print(f"  更新后 Q 矩阵中 1 的数量: {updated_Q.sum()}")
    print(f"  差异元素数量: {diff_count}")
    
    project_root = get_project_root()
    output_path = project_root / 'outputs' / 'q_matrix_updated.npy'
    np.save(output_path, updated_Q)
    print(f"\n已保存更新后的 Q 矩阵: {output_path}")
    
    return updated_Q, summary


def scenario_incremental_update():
    """场景: 增量更新 - 新学生作答后逐步更新 Q 矩阵"""
    
    print("\n" + "=" * 70)
    print("场景演示: 增量更新 - 新学生作答后逐步更新 Q 矩阵")
    print("=" * 70)
    
    mastery, responses, Q, item_ids = load_data()
    
    inferrer = BloomRelationInferrer(
        alpha_prior=2.0,
        beta_prior=2.0,
        min_samples=5,
        confidence_threshold=0.55
    )
    
    print("\n[步骤 1] 推断维度关系...")
    relation_matrix = inferrer.infer_relations(mastery, responses, Q)
    
    updater = DynamicQMatrixUpdater(inferrer, update_threshold=0.5)
    updater.initialize_evidence_matrix(Q.shape[0])
    
    print("\n[步骤 2] 模拟增量更新过程...")
    
    current_Q = Q.copy()
    
    example_students = [0, 10, 25, 50, 75]
    
    for student_idx in example_students:
        student_m = mastery[student_idx]
        student_resp = responses[student_idx]
        
        print(f"\n学生 {student_idx} 作答:")
        
        answered_correctly = np.where(student_resp == 1)[0]
        example_items = answered_correctly[:3] if len(answered_correctly) >= 3 else answered_correctly
        
        for item_idx in example_items:
            old_q = current_Q[item_idx].copy()
            new_q, updates = updater.update_item_q_vector(
                item_idx, current_Q[item_idx], student_m, student_resp[item_idx]
            )
            
            if updates:
                current_Q[item_idx] = new_q
                print(f"  题目 {item_idx}: 更新了 {len(updates)} 个维度")
                for update in updates:
                    print(f"    - {update['attr']}: {update['reason']}")
    
    print("\n[步骤 3] 最终 Q 矩阵统计:")
    print(f"  原始 1 的数量: {Q.sum()}")
    print(f"  更新后 1 的数量: {current_Q.sum()}")
    print(f"  新增标注数量: {current_Q.sum() - Q.sum()}")
    
    return current_Q


def print_dimension_relation_analysis():
    """打印维度关系的详细分析"""
    
    print("\n" + "=" * 70)
    print("Bloom 六维度关系深度分析")
    print("=" * 70)
    
    project_root = get_project_root()
    relations_path = project_root / 'outputs' / 'bloom_relations.json'
    
    if not relations_path.exists():
        print("请先运行维度关系推断")
        return
    
    with open(relations_path, 'r', encoding='utf-8') as f:
        relations = json.load(f)
    
    print("\n[层级依赖关系]")
    print("  Bloom 认知目标分类是一个层级结构，高阶能力依赖低阶能力:")
    print("  记忆(1) → 理解(2) → 应用(3) → 分析(4) → 评价(5) → 创造(6)")
    
    print("\n[推断出的强关联关系]")
    for rel in relations['strong_relations']:
        from_attr = rel['from']
        to_attr = rel['to']
        prob = rel['probability']
        conf = rel['confidence']
        
        from_cn = BLOOM_ATTRS_CN[BLOOM_ATTRS.index(from_attr)]
        to_cn = BLOOM_ATTRS_CN[BLOOM_ATTRS.index(to_attr)]
        
        print(f"  {from_cn} → {to_cn}: P = {prob:.3f}, 置信度 = {conf:.3f}")
    
    print("\n[教学启示]")
    print("  1. 如果学生掌握了高阶维度（如创造），通常也掌握了低阶维度")
    print("  2. 当学生在某维度题目上表现良好，可以考虑给该题目标注相关维度")
    print("  3. 这有助于更准确地诊断学生的认知状态")


def main():
    """运行所有场景演示"""
    
    print("\n" + "=" * 70)
    print("Bloom 六维度动态 Q 矩阵更新系统")
    print("=" * 70)
    
    scenario_student_answers_creation_item()
    
    scenario_batch_update_with_responses()
    
    scenario_incremental_update()
    
    print_dimension_relation_analysis()
    
    print("\n" + "=" * 70)
    print("演示完成!")
    print("=" * 70)


if __name__ == '__main__':
    main()
