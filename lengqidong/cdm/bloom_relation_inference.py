"""
Bloom 六维度关系推断模块
========================
功能: 使用贝叶斯后验 + 二分法推断 Bloom 六个认知维度之间的相互映射关系
     并基于学生作答动态更新题目的 Q 矩阵标签

核心思想:
  1. 高阶维度依赖低阶维度（如"创造"需要"分析"、"应用"等作为基础）
  2. 通过学生作答数据，用贝叶斯推断维度间的条件概率 P(维度j=1 | 维度i=1)
  3. 二分法搜索最优的维度依赖阈值
  4. 当学生在某维度题目上答对，根据推断的关系更新题目的其他维度标签

输入:
  - 作答矩阵 R (N, J)
  - Q 矩阵 (J, 6)
  - 学生掌握向量 (N, 6)

输出:
  - 维度关系矩阵 REL (6, 6): REL[i,j] = P(维度j被掌握 | 维度i被掌握)
  - 更新后的 Q 矩阵
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from scipy import stats
import json


N_ATTRS = 6
BLOOM_ATTRS = ['memory', 'comprehension', 'application', 'analysis', 'evaluation', 'creation']
BLOOM_ATTRS_CN = ['记忆', '理解', '应用', '分析', '评价', '创造']

BLOOM_HIERARCHY = {
    'memory': 1,
    'comprehension': 2,
    'application': 3,
    'analysis': 4,
    'evaluation': 5,
    'creation': 6
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


class BloomRelationInferrer:
    """Bloom 六维度关系推断器
    
    使用贝叶斯后验估计维度间的条件概率关系
    """
    
    def __init__(self, 
                 alpha_prior: float = 1.0,
                 beta_prior: float = 1.0,
                 min_samples: int = 5,
                 confidence_threshold: float = 0.6):
        """
        参数:
            alpha_prior: Beta 分布的 alpha 参数（成功次数先验）
            beta_prior: Beta 分布的 beta 参数（失败次数先验）
            min_samples: 最小样本数，低于此值不更新关系
            confidence_threshold: 置信度阈值，用于二分法判断
        """
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.min_samples = min_samples
        self.confidence_threshold = confidence_threshold
        
        self.relation_matrix = np.zeros((N_ATTRS, N_ATTRS))
        self.relation_confidence = np.zeros((N_ATTRS, N_ATTRS))
        self.sample_counts = np.zeros((N_ATTRS, N_ATTRS, 2))
        
    def compute_posterior(self, 
                          success_count: int, 
                          failure_count: int) -> Tuple[float, float]:
        """计算 Beta 后验分布的均值和方差
        
        后验分布: Beta(alpha_prior + success, beta_prior + failure)
        
        返回:
            (后验均值, 后验标准差)
        """
        alpha_post = self.alpha_prior + success_count
        beta_post = self.beta_prior + failure_count
        
        mean = alpha_post / (alpha_post + beta_post)
        var = (alpha_post * beta_post) / ((alpha_post + beta_post)**2 * (alpha_post + beta_post + 1))
        std = np.sqrt(var)
        
        return mean, std
    
    def binary_search_threshold(self,
                                mastery: np.ndarray,
                                source_attr: int,
                                target_attr: int,
                                low: float = 0.3,
                                high: float = 0.9,
                                tolerance: float = 0.05,
                                max_iter: int = 20) -> float:
        """二分法搜索最优的掌握度阈值
        
        目标: 找到一个阈值 θ，使得 P(目标维度=1 | 源维度掌握度 > θ) 最大化
        同时保持足够的样本量
        
        参数:
            mastery: (N, 6) 学生掌握度矩阵
            source_attr: 源维度索引
            target_attr: 目标维度索引
            low: 搜索下界
            high: 搜索上界
            tolerance: 收敛容差
            max_iter: 最大迭代次数
            
        返回:
            最优阈值
        """
        best_threshold = (low + high) / 2
        best_score = 0.0
        
        for _ in range(max_iter):
            mid = (low + high) / 2
            
            above_mask = mastery[:, source_attr] >= mid
            n_above = above_mask.sum()
            
            if n_above < self.min_samples:
                high = mid
                continue
            
            target_mastered = mastery[above_mask, target_attr]
            success_rate = (target_mastered >= 0.5).mean()
            
            below_mask = mastery[:, source_attr] < mid
            if below_mask.sum() >= self.min_samples:
                baseline_rate = (mastery[below_mask, target_attr] >= 0.5).mean()
            else:
                baseline_rate = 0.5
            
            score = success_rate - baseline_rate
            
            if score > best_score:
                best_score = score
                best_threshold = mid
            
            if score > 0.1:
                low = mid
            else:
                high = mid
            
            if high - low < tolerance:
                break
        
        return best_threshold
    
    def infer_relations(self, 
                        mastery: np.ndarray,
                        responses: np.ndarray,
                        Q: np.ndarray) -> np.ndarray:
        """推断维度间的关系矩阵
        
        参数:
            mastery: (N, 6) 学生掌握度矩阵
            responses: (N, J) 作答矩阵
            Q: (J, 6) Q 矩阵
            
        返回:
            relation_matrix: (6, 6) 关系矩阵
        """
        N, K = mastery.shape
        
        for i in range(K):
            for j in range(K):
                if i == j:
                    self.relation_matrix[i, j] = 1.0
                    self.relation_confidence[i, j] = 1.0
                    continue
                
                threshold = self.binary_search_threshold(mastery, i, j)
                
                above_mask = mastery[:, i] >= threshold
                n_above = above_mask.sum()
                
                if n_above < self.min_samples:
                    self.relation_matrix[i, j] = 0.5
                    self.relation_confidence[i, j] = 0.0
                    continue
                
                target_above = mastery[above_mask, j]
                success_count = (target_above >= 0.5).sum()
                failure_count = n_above - success_count
                
                self.sample_counts[i, j, 0] = success_count
                self.sample_counts[i, j, 1] = failure_count
                
                mean, std = self.compute_posterior(success_count, failure_count)
                self.relation_matrix[i, j] = mean
                self.relation_confidence[i, j] = 1.0 - std * 2
        
        self._apply_hierarchy_constraints()
        
        return self.relation_matrix
    
    def _apply_hierarchy_constraints(self):
        """应用 Bloom 层级约束
        
        规则: 高阶维度依赖低阶维度
        - 如果 P(j|i) > threshold 且 层级(j) > 层级(i)，则保留
        - 如果 P(j|i) > threshold 但 层级(j) < 层级(i)，则削弱
        """
        for i in range(N_ATTRS):
            for j in range(N_ATTRS):
                if i == j:
                    continue
                
                level_i = BLOOM_HIERARCHY[BLOOM_ATTRS[i]]
                level_j = BLOOM_HIERARCHY[BLOOM_ATTRS[j]]
                
                if level_j > level_i:
                    pass
                elif level_j < level_i:
                    self.relation_matrix[i, j] *= 0.5
                    self.relation_confidence[i, j] *= 0.7
    
    def update_q_vector(self,
                        q_vector: np.ndarray,
                        source_attr: int,
                        mastery_level: float,
                        correct: bool) -> Tuple[np.ndarray, Dict]:
        """根据学生作答更新 Q 向量
        
        核心逻辑:
          - 如果学生在某维度答对题目，且该维度掌握度较高
          - 则根据推断的维度关系，给题目标注相关维度
        
        参数:
            q_vector: (6,) 原始 Q 向量
            source_attr: 学生答对的维度索引
            mastery_level: 学生在该维度的掌握度
            correct: 是否答对
            
        返回:
            updated_q: 更新后的 Q 向量
            update_info: 更新信息字典
        """
        updated_q = q_vector.copy()
        update_info = {
            'source_attr': BLOOM_ATTRS[source_attr],
            'mastery_level': mastery_level,
            'correct': correct,
            'updates': []
        }
        
        if not correct or mastery_level < 0.5:
            return updated_q, update_info
        
        if q_vector[source_attr] == 0:
            confidence = 0.5 + 0.5 * mastery_level
            updated_q[source_attr] = 1
            update_info['updates'].append({
                'attr': BLOOM_ATTRS[source_attr],
                'old_value': 0,
                'new_value': 1,
                'confidence': confidence,
                'reason': '学生答对该维度题目'
            })
        
        for j in range(N_ATTRS):
            if j == source_attr:
                continue
            
            relation_prob = self.relation_matrix[source_attr, j]
            relation_conf = self.relation_confidence[source_attr, j]
            
            if relation_prob > self.confidence_threshold and relation_conf > 0.5:
                if q_vector[j] == 0:
                    update_strength = relation_prob * mastery_level * relation_conf
                    
                    if update_strength > 0.4:
                        new_value = min(1.0, update_strength)
                        updated_q[j] = 1
                        
                        update_info['updates'].append({
                            'attr': BLOOM_ATTRS[j],
                            'old_value': 0,
                            'new_value': 1,
                            'confidence': update_strength,
                            'reason': f'基于{BLOOM_ATTRS[source_attr]}维度推断 (P={relation_prob:.3f})'
                        })
        
        return updated_q, update_info
    
    def get_relation_summary(self) -> Dict:
        """获取维度关系摘要"""
        summary = {
            'relation_matrix': self.relation_matrix.tolist(),
            'confidence_matrix': self.relation_confidence.tolist(),
            'strong_relations': [],
            'interpretation': {}
        }
        
        for i in range(N_ATTRS):
            for j in range(N_ATTRS):
                if i != j and self.relation_matrix[i, j] > self.confidence_threshold:
                    summary['strong_relations'].append({
                        'from': BLOOM_ATTRS[i],
                        'to': BLOOM_ATTRS[j],
                        'probability': float(self.relation_matrix[i, j]),
                        'confidence': float(self.relation_confidence[i, j])
                    })
        
        for i, attr in enumerate(BLOOM_ATTRS):
            related = []
            for j in range(N_ATTRS):
                if i != j and self.relation_matrix[i, j] > self.confidence_threshold:
                    related.append(f"{BLOOM_ATTRS[j]}({self.relation_matrix[i, j]:.2f})")
            summary['interpretation'][attr] = f"掌握{BLOOM_ATTRS_CN[i]}通常意味着也掌握: {', '.join(related) if related else '无强关联'}"
        
        return summary


class DynamicQMatrixUpdater:
    """动态 Q 矩阵更新器
    
    基于学生作答数据动态更新题目的认知维度标签
    """
    
    def __init__(self, 
                 inferrer: BloomRelationInferrer,
                 update_threshold: float = 0.5,
                 min_evidence: int = 3):
        """
        参数:
            inferrer: 维度关系推断器
            update_threshold: 更新阈值
            min_evidence: 最小证据数，需要多个学生在同一维度答对才更新
        """
        self.inferrer = inferrer
        self.update_threshold = update_threshold
        self.min_evidence = min_evidence
        
        self.evidence_matrix = None
        self.update_history = []
    
    def initialize_evidence_matrix(self, n_items: int):
        """初始化证据矩阵"""
        self.evidence_matrix = np.zeros((n_items, N_ATTRS, 2))
    
    def record_response(self,
                        item_idx: int,
                        student_mastery: np.ndarray,
                        response: int,
                        q_vector: np.ndarray):
        """记录学生作答证据
        
        参数:
            item_idx: 题目索引
            student_mastery: (6,) 学生掌握向量
            response: 作答结果 (0/1)
            q_vector: (6,) 题目 Q 向量
        """
        for attr in range(N_ATTRS):
            if q_vector[attr] == 1:
                if response == 1:
                    self.evidence_matrix[item_idx, attr, 0] += 1
                else:
                    self.evidence_matrix[item_idx, attr, 1] += 1
    
    def update_item_q_vector(self,
                             item_idx: int,
                             q_vector: np.ndarray,
                             student_mastery: np.ndarray,
                             response: int) -> Tuple[np.ndarray, List[Dict]]:
        """更新单个题目的 Q 向量
        
        参数:
            item_idx: 题目索引
            q_vector: (6,) 原始 Q 向量
            student_mastery: (6,) 学生掌握向量
            response: 作答结果 (0/1)
            
        返回:
            updated_q: 更新后的 Q 向量
            updates: 更新列表
        """
        updated_q = q_vector.copy()
        updates = []
        
        if response != 1:
            return updated_q, updates
        
        for attr in range(N_ATTRS):
            if student_mastery[attr] >= self.update_threshold:
                new_q, update_info = self.inferrer.update_q_vector(
                    q_vector, attr, student_mastery[attr], True
                )
                
                if update_info['updates']:
                    for update in update_info['updates']:
                        attr_idx = BLOOM_ATTRS.index(update['attr'])
                        if updated_q[attr_idx] == 0 and update['confidence'] >= 0.5:
                            updated_q[attr_idx] = 1
                            updates.append({
                                'item_idx': item_idx,
                                'attr': update['attr'],
                                'confidence': update['confidence'],
                                'reason': update['reason']
                            })
        
        return updated_q, updates
    
    def batch_update_q_matrix(self,
                              Q: np.ndarray,
                              mastery: np.ndarray,
                              responses: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """批量更新 Q 矩阵
        
        参数:
            Q: (J, 6) 原始 Q 矩阵
            mastery: (N, 6) 学生掌握矩阵
            responses: (N, J) 作答矩阵
            
        返回:
            updated_Q: 更新后的 Q 矩阵
            summary: 更新摘要
        """
        J = Q.shape[0]
        updated_Q = Q.copy()
        
        self.initialize_evidence_matrix(J)
        
        total_updates = 0
        attr_update_counts = {attr: 0 for attr in BLOOM_ATTRS}
        
        for i in range(J):
            for s in range(mastery.shape[0]):
                if responses[s, i] == 1:
                    new_q, updates = self.update_item_q_vector(
                        i, updated_Q[i], mastery[s], responses[s, i]
                    )
                    
                    if updates:
                        updated_Q[i] = new_q
                        total_updates += len(updates)
                        for update in updates:
                            attr_update_counts[update['attr']] += 1
                        
                        self.update_history.append({
                            'item_idx': i,
                            'student_idx': s,
                            'updates': updates
                        })
        
        summary = {
            'total_updates': total_updates,
            'attr_update_counts': attr_update_counts,
            'update_rate': total_updates / (J * N_ATTRS) if J > 0 else 0
        }
        
        return updated_Q, summary


def demonstrate_bloom_inference():
    """演示 Bloom 维度关系推断"""
    print("=" * 60)
    print("Bloom 六维度关系推断演示")
    print("=" * 60)
    
    project_root = get_project_root()
    
    mastery_path = project_root / 'outputs' / 'neuralcdm_mastery_prob.csv'
    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    
    if not mastery_path.exists():
        print(f"错误: 找不到掌握度文件 {mastery_path}")
        print("请先运行 neural_cdm.py 生成掌握度数据")
        return
    
    mastery_df = pd.read_csv(mastery_path)
    mastery = mastery_df[BLOOM_ATTRS].values
    
    resp_df = pd.read_csv(resp_path)
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses = resp_df[item_ids].values
    
    Q = np.load(q_path)
    
    print(f"\n数据加载完成:")
    print(f"  学生数: {mastery.shape[0]}")
    print(f"  题目数: {Q.shape[0]}")
    print(f"  属性数: {N_ATTRS}")
    
    inferrer = BloomRelationInferrer(
        alpha_prior=2.0,
        beta_prior=2.0,
        min_samples=5,
        confidence_threshold=0.55
    )
    
    print("\n正在推断维度间关系...")
    relation_matrix = inferrer.infer_relations(mastery, responses, Q)
    
    print("\n" + "=" * 60)
    print("维度关系矩阵 (P(列维度=1 | 行维度=1)):")
    print("=" * 60)
    
    header = "          " + "  ".join([f"{a[:5]:>6}" for a in BLOOM_ATTRS])
    print(header)
    print("-" * 60)
    
    for i, attr in enumerate(BLOOM_ATTRS):
        row = f"{attr:>10} "
        for j in range(N_ATTRS):
            row += f"{relation_matrix[i, j]:>6.3f} "
        print(row)
    
    print("\n" + "=" * 60)
    print("强关联关系 (P > 0.55):")
    print("=" * 60)
    
    for i in range(N_ATTRS):
        for j in range(N_ATTRS):
            if i != j and relation_matrix[i, j] > 0.55:
                print(f"  {BLOOM_ATTRS_CN[i]} → {BLOOM_ATTRS_CN[j]}: "
                      f"P = {relation_matrix[i, j]:.3f}, "
                      f"置信度 = {inferrer.relation_confidence[i, j]:.3f}")
    
    print("\n" + "=" * 60)
    print("维度关系解读:")
    print("=" * 60)
    
    summary = inferrer.get_relation_summary()
    for attr, interp in summary['interpretation'].items():
        print(f"  {interp}")
    
    print("\n" + "=" * 60)
    print("动态 Q 矩阵更新演示")
    print("=" * 60)
    
    updater = DynamicQMatrixUpdater(inferrer, update_threshold=0.5)
    
    example_q = Q[0].copy()
    print(f"\n原始 Q 向量 (题目 0): {example_q}")
    
    high_create_students = np.where(mastery[:, 5] > 0.7)[0]
    if len(high_create_students) > 0:
        student_idx = high_create_students[0]
        student_m = mastery[student_idx]
        print(f"\n学生 {student_idx} 的掌握度:")
        for i, attr in enumerate(BLOOM_ATTRS):
            print(f"  {BLOOM_ATTRS_CN[i]}: {student_m[i]:.3f}")
        
        updated_q, update_info = inferrer.update_q_vector(
            example_q, 5, student_m[5], True
        )
        
        print(f"\n更新后的 Q 向量: {updated_q}")
        print(f"\n更新详情:")
        for update in update_info['updates']:
            print(f"  - {update['attr']}: {update['old_value']} → {update['new_value']}")
            print(f"    置信度: {update['confidence']:.3f}")
            print(f"    原因: {update['reason']}")
    
    output_path = project_root / 'outputs' / 'bloom_relations.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'relation_matrix': relation_matrix.tolist(),
            'confidence_matrix': inferrer.relation_confidence.tolist(),
            'interpretation': summary['interpretation'],
            'strong_relations': summary['strong_relations']
        }, f, ensure_ascii=False, indent=2)
    
    print(f"\n已保存维度关系到: {output_path}")
    
    return inferrer, relation_matrix


if __name__ == '__main__':
    demonstrate_bloom_inference()
