"""
个人 Q 矩阵推断模块
==================
核心逻辑:
  1. 每个学生作答后，根据答对/答错和维度关系，生成个人 Q 矩阵
     - 答对某维度题目 → 给该维度正值贡献 (0.5-1.0)
     - 答错某维度题目 → 给该维度负值贡献 (0-0.5)
     - 根据维度关系传播到其他维度
  2. 100个学生 → 100个个人 Q 矩阵
  3. 聚合（取交集/平均）得到群体推断 Q 矩阵
  4. 与 LLM 标定的 Q 矩阵加权融合 → 最终 Q 矩阵

输出:
  - 个人 Q 矩阵: (N, J, K) 每个学生对每道题的维度贡献
  - 群体 Q 矩阵: (J, K) 聚合后的推断矩阵
  - 最终 Q 矩阵: (J, K) 融合 LLM 和群体推断的结果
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
    """Bloom 六维度关系推断器 - 使用贝叶斯后验 + 二分法"""
    
    def __init__(self, 
                 alpha_prior: float = 2.0,
                 beta_prior: float = 2.0,
                 min_samples: int = 5):
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.min_samples = min_samples
        
        self.relation_matrix = np.zeros((N_ATTRS, N_ATTRS))
        self.relation_confidence = np.zeros((N_ATTRS, N_ATTRS))
        
    def compute_posterior(self, success: int, failure: int) -> Tuple[float, float]:
        """Beta 后验分布的均值和标准差"""
        alpha_post = self.alpha_prior + success
        beta_post = self.beta_prior + failure
        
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
                                max_iter: int = 15) -> float:
        """二分法搜索最优掌握度阈值"""
        best_threshold = (low + high) / 2
        best_score = 0.0
        
        for _ in range(max_iter):
            mid = (low + high) / 2
            
            above_mask = mastery[:, source_attr] >= mid
            n_above = above_mask.sum()
            
            if n_above < self.min_samples:
                high = mid
                continue
            
            target_above = mastery[above_mask, target_attr]
            success_rate = (target_above >= 0.5).mean()
            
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
    
    def infer_relations(self, mastery: np.ndarray) -> np.ndarray:
        """推断维度间的关系矩阵"""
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
                success = (target_above >= 0.5).sum()
                failure = n_above - success
                
                mean, std = self.compute_posterior(success, failure)
                self.relation_matrix[i, j] = mean
                self.relation_confidence[i, j] = 1.0 - std * 2
        
        self._apply_hierarchy_constraints()
        
        return self.relation_matrix
    
    def _apply_hierarchy_constraints(self):
        """应用 Bloom 层级约束"""
        for i in range(N_ATTRS):
            for j in range(N_ATTRS):
                if i == j:
                    continue
                
                level_i = BLOOM_HIERARCHY[BLOOM_ATTRS[i]]
                level_j = BLOOM_HIERARCHY[BLOOM_ATTRS[j]]
                
                if level_j < level_i:
                    self.relation_matrix[i, j] *= 0.5
                    self.relation_confidence[i, j] *= 0.7
    
    def get_relations(self) -> np.ndarray:
        return self.relation_matrix


class PersonalQMatrixGenerator:
    """个人 Q 矩阵生成器
    
    根据学生作答情况，为每个学生生成个人 Q 矩阵
    """
    
    def __init__(self, 
                 relation_matrix: np.ndarray,
                 positive_range: Tuple[float, float] = (0.5, 1.0),
                 negative_range: Tuple[float, float] = (0.0, 0.5)):
        """
        参数:
            relation_matrix: (K, K) 维度关系矩阵
            positive_range: 答对时的正值范围
            negative_range: 答错时的负值范围
        """
        self.relation_matrix = relation_matrix
        self.positive_range = positive_range
        self.negative_range = negative_range
    
    def compute_contribution(self, 
                            mastery: float,
                            correct: bool,
                            relation_prob: float = 1.0) -> float:
        """计算单个维度的贡献值
        
        参数:
            mastery: 学生在该维度的掌握度
            correct: 是否答对
            relation_prob: 维度关系概率
            
        返回:
            贡献值 (正或负)
        """
        if correct:
            base = self.positive_range[0] + mastery * (self.positive_range[1] - self.positive_range[0])
            contribution = base * relation_prob
        else:
            base = self.negative_range[0] + (1 - mastery) * (self.negative_range[1] - self.negative_range[0])
            contribution = -base * relation_prob
        
        return contribution
    
    def generate_personal_q_matrix(self,
                                   student_mastery: np.ndarray,
                                   responses: np.ndarray,
                                   original_Q: np.ndarray) -> np.ndarray:
        """生成单个学生的个人 Q 矩阵
        
        参数:
            student_mastery: (K,) 学生掌握向量
            responses: (J,) 该学生的作答向量 (0/1)
            original_Q: (J, K) 原始 Q 矩阵
            
        返回:
            personal_Q: (J, K) 个人 Q 矩阵，每个元素是贡献值
        """
        J, K = original_Q.shape
        personal_Q = np.zeros((J, K))
        
        for j in range(J):
            for k in range(K):
                if original_Q[j, k] == 1:
                    direct_contribution = self.compute_contribution(
                        student_mastery[k], 
                        responses[j] == 1,
                        relation_prob=1.0
                    )
                    personal_Q[j, k] += direct_contribution
                
                for other_k in range(K):
                    if other_k != k and original_Q[j, other_k] == 1:
                        relation_prob = self.relation_matrix[other_k, k]
                        
                        if relation_prob > 0.5:
                            indirect_contribution = self.compute_contribution(
                                student_mastery[k],
                                responses[j] == 1,
                                relation_prob=relation_prob
                            )
                            personal_Q[j, k] += indirect_contribution * 0.5
        
        return personal_Q
    
    def generate_all_personal_q_matrices(self,
                                         mastery: np.ndarray,
                                         responses: np.ndarray,
                                         original_Q: np.ndarray) -> np.ndarray:
        """生成所有学生的个人 Q 矩阵
        
        参数:
            mastery: (N, K) 学生掌握矩阵
            responses: (N, J) 作答矩阵
            original_Q: (J, K) 原始 Q 矩阵
            
        返回:
            personal_Q_all: (N, J, K) 所有学生的个人 Q 矩阵
        """
        N = mastery.shape[0]
        J, K = original_Q.shape
        personal_Q_all = np.zeros((N, J, K))
        
        for i in range(N):
            personal_Q_all[i] = self.generate_personal_q_matrix(
                mastery[i], responses[i], original_Q
            )
        
        return personal_Q_all


class QMatrixAggregator:
    """Q 矩阵聚合器
    
    将所有学生的个人 Q 矩阵聚合为群体推断 Q 矩阵
    """
    
    def __init__(self, 
                 aggregation_method: str = 'intersection',
                 positive_threshold: float = 0.3,
                 negative_threshold: float = -0.3):
        """
        参数:
            aggregation_method: 聚合方法 ('intersection', 'average', 'vote')
            positive_threshold: 正值阈值，超过此值认为该维度存在
            negative_threshold: 负值阈值，低于此值认为该维度不存在
        """
        self.aggregation_method = aggregation_method
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
    
    def aggregate(self, personal_Q_all: np.ndarray) -> np.ndarray:
        """聚合所有个人 Q 矩阵
        
        参数:
            personal_Q_all: (N, J, K) 所有学生的个人 Q 矩阵
            
        返回:
            group_Q: (J, K) 群体推断 Q 矩阵 (连续值)
        """
        N, J, K = personal_Q_all.shape
        
        if self.aggregation_method == 'intersection':
            group_Q = self._intersection_aggregate(personal_Q_all)
        elif self.aggregation_method == 'average':
            group_Q = self._average_aggregate(personal_Q_all)
        elif self.aggregation_method == 'vote':
            group_Q = self._vote_aggregate(personal_Q_all)
        else:
            group_Q = self._average_aggregate(personal_Q_all)
        
        return group_Q
    
    def _intersection_aggregate(self, personal_Q_all: np.ndarray) -> np.ndarray:
        """交集聚合: 取所有学生贡献的交集
        
        逻辑:
          - 如果大多数学生在某维度有正值贡献，则该维度存在
          - 如果大多数学生在某维度有负值贡献，则该维度不存在
          - 否则取平均
        """
        N, J, K = personal_Q_all.shape
        group_Q = np.zeros((J, K))
        
        for j in range(J):
            for k in range(K):
                contributions = personal_Q_all[:, j, k]
                
                positive_count = np.sum(contributions > self.positive_threshold)
                negative_count = np.sum(contributions < self.negative_threshold)
                
                if positive_count > N * 0.5:
                    positive_contrib = contributions[contributions > 0]
                    group_Q[j, k] = positive_contrib.mean() if len(positive_contrib) > 0 else 0.5
                elif negative_count > N * 0.5:
                    group_Q[j, k] = 0.0
                else:
                    group_Q[j, k] = np.clip(contributions.mean(), 0, 1)
        
        return group_Q
    
    def _average_aggregate(self, personal_Q_all: np.ndarray) -> np.ndarray:
        """平均聚合: 取所有学生贡献的平均值"""
        return np.clip(personal_Q_all.mean(axis=0), 0, 1)
    
    def _vote_aggregate(self, personal_Q_all: np.ndarray) -> np.ndarray:
        """投票聚合: 每个学生投票决定维度是否存在"""
        N, J, K = personal_Q_all.shape
        group_Q = np.zeros((J, K))
        
        for j in range(J):
            for k in range(K):
                contributions = personal_Q_all[:, j, k]
                
                votes = np.zeros(N)
                votes[contributions > self.positive_threshold] = 1
                votes[contributions < self.negative_threshold] = 0
                votes[(contributions >= self.negative_threshold) & 
                      (contributions <= self.positive_threshold)] = 0.5
                
                group_Q[j, k] = votes.mean()
        
        return group_Q


class QMatrixFusion:
    """Q 矩阵融合器
    
    将 LLM 标定的 Q 矩阵与群体推断的 Q 矩阵融合
    使用二分法搜索最优融合权重
    """
    
    def __init__(self, 
                 llm_weight: float = None,
                 group_weight: float = None,
                 threshold: float = 0.5):
        """
        参数:
            llm_weight: LLM Q 矩阵的权重 (None 则自动优化)
            group_weight: 群体推断 Q 矩阵的权重 (None 则自动优化)
            threshold: 二值化阈值
        """
        self.llm_weight = llm_weight
        self.group_weight = group_weight
        self.threshold = threshold
        self.optimal_weight = None
        self.optimization_history = []
    
    def compute_fusion_score(self,
                             llm_weight: float,
                             llm_Q: np.ndarray,
                             group_Q: np.ndarray,
                             responses: np.ndarray,
                             mastery: np.ndarray) -> float:
        """计算给定权重下的融合得分
        
        得分 = 预测准确率 + 一致性奖励
        
        参数:
            llm_weight: LLM 权重
            llm_Q: LLM Q 矩阵
            group_Q: 群体 Q 矩阵
            responses: 作答矩阵
            mastery: 掌握度矩阵
            
        返回:
            融合得分 (越高越好)
        """
        group_weight = 1.0 - llm_weight
        
        fused_Q = llm_weight * llm_Q + group_weight * group_Q
        fused_binary = (fused_Q >= self.threshold).astype(int)
        
        N, J = responses.shape
        K = llm_Q.shape[1]
        
        correct_pred = 0
        total_pred = 0
        
        for i in range(N):
            for j in range(J):
                required_attrs = fused_binary[j] == 1
                if required_attrs.any():
                    student_mastered = mastery[i] >= 0.5
                    has_all_required = np.all(student_mastered[required_attrs])
                    
                    predicted_correct = has_all_required
                    actual_correct = responses[i, j] == 1
                    
                    if predicted_correct == actual_correct:
                        correct_pred += 1
                    total_pred += 1
        
        accuracy = correct_pred / total_pred if total_pred > 0 else 0
        
        agreement = np.mean(llm_Q == fused_binary)
        
        score = 0.7 * accuracy + 0.3 * agreement
        
        return score
    
    def optimize_weight_binary_search(self,
                                       llm_Q: np.ndarray,
                                       group_Q: np.ndarray,
                                       responses: np.ndarray,
                                       mastery: np.ndarray,
                                       low: float = 0.1,
                                       high: float = 0.9,
                                       tolerance: float = 0.02,
                                       max_iter: int = 15) -> float:
        """二分法搜索最优融合权重
        
        参数:
            llm_Q: LLM Q 矩阵
            group_Q: 群体 Q 矩阵
            responses: 作答矩阵
            mastery: 掌握度矩阵
            low: 搜索下界
            high: 搜索上界
            tolerance: 收敛容差
            max_iter: 最大迭代次数
            
        返回:
            最优 LLM 权重
        """
        self.optimization_history = []
        
        best_weight = (low + high) / 2
        best_score = 0.0
        
        for iteration in range(max_iter):
            mid = (low + high) / 2
            
            score_mid = self.compute_fusion_score(mid, llm_Q, group_Q, responses, mastery)
            
            left = (low + mid) / 2
            right = (mid + high) / 2
            score_left = self.compute_fusion_score(left, llm_Q, group_Q, responses, mastery)
            score_right = self.compute_fusion_score(right, llm_Q, group_Q, responses, mastery)
            
            self.optimization_history.append({
                'iteration': iteration + 1,
                'weight': mid,
                'score': score_mid,
                'low': low,
                'high': high
            })
            
            if score_mid > best_score:
                best_score = score_mid
                best_weight = mid
            
            if score_left > score_right:
                high = mid
            else:
                low = mid
            
            if high - low < tolerance:
                break
        
        self.optimal_weight = best_weight
        self.llm_weight = best_weight
        self.group_weight = 1.0 - best_weight
        
        return best_weight
    
    def fuse(self, 
             llm_Q: np.ndarray, 
             group_Q: np.ndarray,
             llm_confidence: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
        """融合 LLM 和群体推断的 Q 矩阵
        
        参数:
            llm_Q: (J, K) LLM 标定的 Q 矩阵 (二值)
            group_Q: (J, K) 群体推断的 Q 矩阵 (连续值)
            llm_confidence: (J, K) LLM 的置信度矩阵 (可选)
            
        返回:
            fused_Q_continuous: (J, K) 融合后的连续 Q 矩阵
            fused_Q_binary: (J, K) 融合后的二值 Q 矩阵
        """
        if self.llm_weight is None:
            self.llm_weight = 0.6
            self.group_weight = 0.4
        
        if llm_confidence is not None:
            effective_llm_weight = self.llm_weight * llm_confidence
            effective_group_weight = self.group_weight * np.ones_like(group_Q)
            
            total_weight = effective_llm_weight + effective_group_weight
            fused_Q_continuous = (llm_Q * effective_llm_weight + 
                                  group_Q * effective_group_weight) / total_weight
        else:
            fused_Q_continuous = (self.llm_weight * llm_Q + 
                                  self.group_weight * group_Q)
        
        fused_Q_binary = (fused_Q_continuous >= self.threshold).astype(int)
        
        return fused_Q_continuous, fused_Q_binary


def run_full_pipeline():
    """运行完整的 Q 矩阵推断和融合流程"""
    
    print("=" * 70)
    print("个人 Q 矩阵推断与融合系统")
    print("=" * 70)
    
    project_root = get_project_root()
    
    print("\n[步骤 1] 加载数据...")
    mastery_path = project_root / 'outputs' / 'neuralcdm_mastery_prob.csv'
    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    conf_path = project_root / 'outputs' / 'q_conf_110.npy'
    
    mastery_df = pd.read_csv(mastery_path)
    mastery = mastery_df[BLOOM_ATTRS].values
    
    resp_df = pd.read_csv(resp_path)
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses = resp_df[item_ids].values
    
    llm_Q = np.load(q_path)
    
    llm_confidence = None
    if conf_path.exists():
        llm_confidence = np.load(conf_path)
    
    N, J = responses.shape
    K = N_ATTRS
    
    print(f"  学生数: {N}")
    print(f"  题目数: {J}")
    print(f"  属性数: {K}")
    print(f"  LLM Q 矩阵中 1 的数量: {llm_Q.sum()}")
    
    print("\n[步骤 2] 推断 Bloom 六维度关系...")
    inferrer = BloomRelationInferrer(alpha_prior=2.0, beta_prior=2.0, min_samples=5)
    relation_matrix = inferrer.infer_relations(mastery)
    
    print("\n维度关系矩阵 (P(列维度=1 | 行维度=1)):")
    header = "          " + "  ".join([f"{a[:5]:>6}" for a in BLOOM_ATTRS])
    print(header)
    print("-" * 60)
    for i, attr in enumerate(BLOOM_ATTRS):
        row = f"{attr:>10} "
        for j in range(K):
            row += f"{relation_matrix[i, j]:>6.3f} "
        print(row)
    
    print("\n[步骤 3] 生成每个学生的个人 Q 矩阵...")
    generator = PersonalQMatrixGenerator(
        relation_matrix=relation_matrix,
        positive_range=(0.5, 1.0),
        negative_range=(0.0, 0.5)
    )
    
    personal_Q_all = generator.generate_all_personal_q_matrices(mastery, responses, llm_Q)
    
    print(f"  个人 Q 矩阵形状: {personal_Q_all.shape}")
    print(f"  贡献值范围: [{personal_Q_all.min():.3f}, {personal_Q_all.max():.3f}]")
    
    example_student = 0
    print(f"\n  学生 {example_student} 的个人 Q 矩阵示例 (前5题):")
    for j in range(min(5, J)):
        print(f"    题目 {j}: {personal_Q_all[example_student, j]}")
    
    print("\n[步骤 4] 聚合所有学生的个人 Q 矩阵...")
    aggregator = QMatrixAggregator(
        aggregation_method='intersection',
        positive_threshold=0.3,
        negative_threshold=-0.3
    )
    
    group_Q = aggregator.aggregate(personal_Q_all)
    
    print(f"  群体推断 Q 矩阵形状: {group_Q.shape}")
    print(f"  群体推断 Q 矩阵值范围: [{group_Q.min():.3f}, {group_Q.max():.3f}]")
    print(f"  群体推断 Q 矩阵均值: {group_Q.mean():.3f}")
    
    group_Q_binary = (group_Q >= 0.5).astype(int)
    print(f"  群体推断 Q 矩阵(二值)中 1 的数量: {group_Q_binary.sum()}")
    
    print("\n[步骤 5] 二分法搜索最优融合权重...")
    fusion = QMatrixFusion(threshold=0.5)
    
    optimal_llm_weight = fusion.optimize_weight_binary_search(
        llm_Q, group_Q, responses, mastery,
        low=0.1, high=0.9, tolerance=0.02, max_iter=15
    )
    
    print(f"  二分法搜索过程:")
    for record in fusion.optimization_history[-5:]:
        print(f"    迭代 {record['iteration']}: 权重={record['weight']:.3f}, "
              f"得分={record['score']:.4f}, 范围=[{record['low']:.3f}, {record['high']:.3f}]")
    
    print(f"\n  最优 LLM 权重: {optimal_llm_weight:.3f}")
    print(f"  最优群体权重: {1 - optimal_llm_weight:.3f}")
    
    fused_Q_continuous, fused_Q_binary = fusion.fuse(llm_Q, group_Q, llm_confidence)
    
    print(f"  融合权重: LLM={fusion.llm_weight:.3f}, 群体={fusion.group_weight:.3f} (二分法优化)")
    print(f"  融合后 Q 矩阵值范围: [{fused_Q_continuous.min():.3f}, {fused_Q_continuous.max():.3f}]")
    print(f"  融合后 Q 矩阵(二值)中 1 的数量: {fused_Q_binary.sum()}")
    
    print("\n[步骤 6] 对比分析...")
    print("\n  Q 矩阵对比:")
    print(f"    LLM 标定: {llm_Q.sum()} 个维度标注")
    print(f"    群体推断: {group_Q_binary.sum()} 个维度标注")
    print(f"    融合结果: {fused_Q_binary.sum()} 个维度标注")
    
    diff_llm_group = np.sum(llm_Q != group_Q_binary)
    diff_llm_fused = np.sum(llm_Q != fused_Q_binary)
    diff_group_fused = np.sum(group_Q_binary != fused_Q_binary)
    
    print(f"\n  差异分析:")
    print(f"    LLM vs 群体推断: {diff_llm_group} 个元素不同")
    print(f"    LLM vs 融合结果: {diff_llm_fused} 个元素不同")
    print(f"    群体推断 vs 融合结果: {diff_group_fused} 个元素不同")
    
    print("\n[步骤 7] 保存结果...")
    output_dir = project_root / 'outputs'
    
    np.save(output_dir / 'personal_q_matrices.npy', personal_Q_all)
    print(f"  已保存个人 Q 矩阵: {output_dir / 'personal_q_matrices.npy'}")
    
    np.save(output_dir / 'group_q_matrix.npy', group_Q)
    print(f"  已保存群体推断 Q 矩阵: {output_dir / 'group_q_matrix.npy'}")
    
    np.save(output_dir / 'fused_q_matrix_continuous.npy', fused_Q_continuous)
    print(f"  已保存融合 Q 矩阵(连续): {output_dir / 'fused_q_matrix_continuous.npy'}")
    
    np.save(output_dir / 'fused_q_matrix_binary.npy', fused_Q_binary)
    print(f"  已保存融合 Q 矩阵(二值): {output_dir / 'fused_q_matrix_binary.npy'}")
    
    np.save(output_dir / 'bloom_relation_matrix.npy', relation_matrix)
    print(f"  已保存维度关系矩阵: {output_dir / 'bloom_relation_matrix.npy'}")
    
    summary = {
        'n_students': N,
        'n_items': J,
        'n_attrs': K,
        'llm_q_sum': int(llm_Q.sum()),
        'group_q_sum': int(group_Q_binary.sum()),
        'fused_q_sum': int(fused_Q_binary.sum()),
        'diff_llm_group': int(diff_llm_group),
        'diff_llm_fused': int(diff_llm_fused),
        'fusion_weights': {
            'llm': float(fusion.llm_weight),
            'group': float(fusion.group_weight),
            'optimization_method': 'binary_search'
        },
        'optimization_history': fusion.optimization_history,
        'relation_matrix': relation_matrix.tolist()
    }
    
    with open(output_dir / 'q_matrix_fusion_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  已保存融合摘要: {output_dir / 'q_matrix_fusion_summary.json'}")
    
    print("\n" + "=" * 70)
    print("完成!")
    print("=" * 70)
    
    return personal_Q_all, group_Q, fused_Q_continuous, fused_Q_binary


def analyze_personal_q_matrix(student_idx: int = 0):
    """分析单个学生的个人 Q 矩阵"""
    
    project_root = get_project_root()
    
    personal_Q_all = np.load(project_root / 'outputs' / 'personal_q_matrices.npy')
    responses = pd.read_csv(project_root / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in responses.columns if c != 'student_id']
    responses = responses[item_ids].values
    
    personal_Q = personal_Q_all[student_idx]
    student_responses = responses[student_idx]
    
    print(f"\n学生 {student_idx} 的个人 Q 矩阵分析:")
    print("=" * 70)
    
    correct_items = np.where(student_responses == 1)[0]
    wrong_items = np.where(student_responses == 0)[0]
    
    print(f"\n答对的题目: {len(correct_items)} 道")
    print(f"答错的题目: {len(wrong_items)} 道")
    
    print("\n答对题目的平均维度贡献:")
    if len(correct_items) > 0:
        correct_contrib = personal_Q[correct_items].mean(axis=0)
        for i, (attr, attr_cn) in enumerate(zip(BLOOM_ATTRS, BLOOM_ATTRS_CN)):
            print(f"  {attr_cn}: {correct_contrib[i]:.3f}")
    
    print("\n答错题目的平均维度贡献:")
    if len(wrong_items) > 0:
        wrong_contrib = personal_Q[wrong_items].mean(axis=0)
        for i, (attr, attr_cn) in enumerate(zip(BLOOM_ATTRS, BLOOM_ATTRS_CN)):
            print(f"  {attr_cn}: {wrong_contrib[i]:.3f}")
    
    return personal_Q


if __name__ == '__main__':
    personal_Q_all, group_Q, fused_Q_continuous, fused_Q_binary = run_full_pipeline()
    
    analyze_personal_q_matrix(student_idx=0)
