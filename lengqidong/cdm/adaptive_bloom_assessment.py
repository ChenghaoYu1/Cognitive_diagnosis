"""
自适应 Bloom 维度评估系统 (D+C 混合方案) v2
===========================================
改进:
  1. 自适应初始题 — 基于 relation_matrix 置信度选择最可靠的维度上的题目
  2. CF 动态权重 — correction_alpha 随相似度平滑变化，低相似度低依赖
  3. 贝叶斯 CF — 将匹配学生的掌握度作为 pseudo-observations 更新 Beta 后验
  4. 阶段性确认 — 每个维度独立确认，只对未确认维度继续出题

核心流程:
  1. 学生做2题 → 初步掌握度估计
  2. CF找相似群体 → 贝叶斯方式修正后验
  3. 检查各维度是否确认 (后验标准差 < threshold)
  4. 如存在未确认维度: 自适应选下一题(只针对未确认维度算信息增益) → 作答 → 更新
  5. 全部维度确认 或 达到 max_items → 结束
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from scipy.special import gammaln, digamma
import json
import argparse
from dataclasses import dataclass, field


# Ensure project root is on sys.path for module imports
_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

N_ATTRS = 6
BLOOM_ATTRS = ['memory', 'comprehension', 'application', 'analysis', 'evaluation', 'creation']
BLOOM_ATTRS_CN = ['记忆', '理解', '应用', '分析', '评价', '创造']


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def beta_entropy(alpha: float, beta: float) -> float:
    lnB = gammaln(alpha) + gammaln(beta) - gammaln(alpha + beta)
    return (lnB
            - (alpha - 1) * digamma(alpha)
            - (beta - 1) * digamma(beta)
            + (alpha + beta - 2) * digamma(alpha + beta))


def compute_beta_stats(alpha: np.ndarray, beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = alpha / (alpha + beta)
    var = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
    return mean, np.sqrt(var)


class RapidMasteryEstimator:
    """快速掌握度估计器

    Beta 后验追踪每个维度的掌握度。对无直接观测的维度，
    通过 relation_matrix 从有观测的维度传播信号。
    """

    def __init__(self,
                 relation_matrix: np.ndarray,
                 alpha_prior: float = 2.0,
                 beta_prior: float = 2.0):
        self.relation_matrix = relation_matrix
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior

    def estimate(self,
                 answered_items: np.ndarray,
                 responses: np.ndarray,
                 Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(answered_items)
        q_answered = Q[answered_items]

        direct_alpha = np.full(N_ATTRS, self.alpha_prior)
        direct_beta = np.full(N_ATTRS, self.beta_prior)
        has_direct = np.zeros(N_ATTRS, dtype=bool)
        n_direct = np.zeros(N_ATTRS, dtype=int)

        for k in range(N_ATTRS):
            mask = q_answered[:, k] == 1
            n_tested = mask.sum()
            if n_tested > 0:
                n_direct[k] = n_tested
                has_direct[k] = True
                correct = responses[mask].sum()
                direct_alpha[k] += correct
                direct_beta[k] += n_tested - correct

        direct_mean, direct_std = compute_beta_stats(direct_alpha, direct_beta)

        mastery_mean = direct_mean.copy()
        mastery_std = direct_std.copy()
        alpha_post = direct_alpha.copy()
        beta_post = direct_beta.copy()

        for k in range(N_ATTRS):
            if not has_direct[k]:
                propagated_means = []
                propagated_stds = []
                weights = []

                for i in range(N_ATTRS):
                    if has_direct[i] and n_direct[i] > 0:
                        rel = self.relation_matrix[i, k]
                        if rel > 0.5:
                            prop_mean = direct_mean[i] * rel
                            prop_std = direct_std[i] * rel
                            w = n_direct[i] * (1.0 - direct_std[i])
                            propagated_means.append(prop_mean)
                            propagated_stds.append(prop_std)
                            weights.append(w)

                if propagated_means:
                    weights = np.array(weights)
                    weights = weights / weights.sum()
                    weighted_mean = np.average(propagated_means, weights=weights)
                    weighted_var = np.average(
                        np.array(propagated_stds) ** 2, weights=weights
                    ) + np.var(propagated_means, ddof=0)

                    mastery_mean[k] = weighted_mean
                    mastery_std[k] = np.sqrt(weighted_var)

                    mu = mastery_mean[k]
                    sigma2 = mastery_std[k] ** 2
                    if mu > 0 and mu < 1 and sigma2 > 0:
                        c = (mu * (1 - mu) / sigma2) - 1
                        if c > 0:
                            alpha_post[k] = mu * c
                            beta_post[k] = (1 - mu) * c
                        else:
                            alpha_post[k] = self.alpha_prior
                            beta_post[k] = self.beta_prior
                    else:
                        alpha_post[k] = self.alpha_prior
                        beta_post[k] = self.beta_prior

        return mastery_mean, mastery_std, alpha_post, beta_post

    def update_with_new_response(self,
                                 alpha_post: np.ndarray,
                                 beta_post: np.ndarray,
                                 item_idx: int,
                                 response: int,
                                 Q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_vec = Q[item_idx]
        new_alpha = alpha_post.copy()
        new_beta = beta_post.copy()

        for k in range(N_ATTRS):
            if q_vec[k] == 1:
                if response == 1:
                    new_alpha[k] += 1
                else:
                    new_beta[k] += 1

        new_mean, new_std = compute_beta_stats(new_alpha, new_beta)
        return new_mean, new_std, new_alpha, new_beta


class CollaborativeFilterMatcher:
    """协同过滤匹配器 (贝叶斯版本)

    余弦相似度找 top-K 相似学生，将匹配信息作为伪观测更新 Beta 后验。
    """

    def __init__(self,
                 historical_mastery: np.ndarray,
                 historical_ids: Optional[List[str]] = None,
                 top_k: int = 5,
                 base_alpha: float = 0.3):
        self.historical_mastery = historical_mastery
        self.historical_ids = historical_ids
        self.top_k = min(top_k, len(historical_mastery))
        self.base_alpha = base_alpha

    def find_similar(self, mastery_mean: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        norm_hist = np.linalg.norm(self.historical_mastery, axis=1)
        norm_cur = np.linalg.norm(mastery_mean)

        if norm_cur < 1e-10 or np.any(norm_hist < 1e-10):
            similarities = np.zeros(len(self.historical_mastery))
        else:
            similarities = (self.historical_mastery @ mastery_mean) / (norm_hist * norm_cur)

        top_k = min(self.top_k, len(similarities))
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        top_scores = similarities[top_indices]

        positive_mask = top_scores > 0
        if positive_mask.any():
            valid_indices = top_indices[positive_mask]
            valid_scores = top_scores[positive_mask]
            weights = valid_scores / valid_scores.sum()
            cf_mastery = np.average(self.historical_mastery[valid_indices], axis=0, weights=weights)
        else:
            valid_indices = top_indices[:1]
            valid_scores = top_scores[:1]
            cf_mastery = self.historical_mastery[valid_indices[0]]

        return valid_indices, valid_scores, cf_mastery

    def get_dynamic_alpha(self, matched_scores: np.ndarray) -> float:
        mean_sim = float(np.mean(matched_scores)) if len(matched_scores) > 0 else 0
        return self.base_alpha * max(0.0, mean_sim)

    def get_bayesian_update(self,
                            matched_indices: np.ndarray,
                            matched_scores: np.ndarray,
                            alpha_post: np.ndarray,
                            beta_post: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """贝叶斯 CF: 将匹配学生信息作为伪观测更新 Beta 后验

        原理: matched 学生掌握度的加权均值作为额外证据，
        伪观测数 proportional to 匹配数量×平均相似度，
        从而正确收紧后验分布。
        """
        n_matched = len(matched_indices)
        if n_matched == 0:
            return alpha_post, beta_post

        mean_sim = float(np.mean(matched_scores))
        if mean_sim <= 0:
            return alpha_post, beta_post

        weights = matched_scores / matched_scores.sum()
        cf_mean = np.average(self.historical_mastery[matched_indices], axis=0, weights=weights)

        matched_masteries = self.historical_mastery[matched_indices]
        weighted_var = np.average((matched_masteries - cf_mean) ** 2, axis=0, weights=weights)

        safe_var = np.maximum(weighted_var, 1e-10)
        n_eff_per_dim = np.where(
            weighted_var > 1e-10,
            cf_mean * (1.0 - cf_mean) / safe_var - 1.0,
            10.0
        )
        n_eff_per_dim = np.nan_to_num(n_eff_per_dim, nan=10.0)
        n_eff_per_dim = np.clip(n_eff_per_dim, 0.5, 10.0)
        n_eff_per_dim *= mean_sim * 0.15

        new_alpha = alpha_post.copy()
        new_beta = beta_post.copy()
        for k in range(N_ATTRS):
            new_alpha[k] += n_eff_per_dim[k] * cf_mean[k]
            new_beta[k] += n_eff_per_dim[k] * (1.0 - cf_mean[k])

        return new_alpha, new_beta


class AdaptiveItemSelector:
    """自适应出题器

    支持信息增益最大 / 不确定性采样两种策略。
    可传入 confirmed_mask 只针对未确认维度选择题目。
    """

    def __init__(self,
                 Q: np.ndarray,
                 strategy: str = 'info_gain'):
        self.Q = Q
        self.strategy = strategy
        self.n_items = Q.shape[0]

    def compute_item_info_gain(self,
                               item_idx: int,
                               alpha_post: np.ndarray,
                               beta_post: np.ndarray,
                               confirmed_mask: Optional[np.ndarray] = None) -> float:
        q_vec = self.Q[item_idx]
        if confirmed_mask is None:
            confirmed_mask = np.zeros(N_ATTRS, dtype=bool)

        relevant = q_vec.astype(bool) & (~confirmed_mask)
        if not relevant.any():
            return 0.0

        current_entropy = sum(
            beta_entropy(alpha_post[k], beta_post[k])
            for k in np.where(relevant)[0]
        )

        p_correct = 1.0
        for k in np.where(relevant)[0]:
            p_correct *= alpha_post[k] / (alpha_post[k] + beta_post[k])

        alpha_correct = alpha_post.copy()
        beta_wrong = beta_post.copy()
        for k in np.where(relevant)[0]:
            alpha_correct[k] += 1
            beta_wrong[k] += 1

        entropy_correct = sum(
            beta_entropy(alpha_correct[k], beta_post[k])
            for k in np.where(relevant)[0]
        )
        entropy_wrong = sum(
            beta_entropy(alpha_post[k], beta_wrong[k])
            for k in np.where(relevant)[0]
        )

        expected_entropy = p_correct * entropy_correct + (1 - p_correct) * entropy_wrong
        return max(0, current_entropy - expected_entropy)

    def select_item(self,
                    alpha_post: np.ndarray,
                    beta_post: np.ndarray,
                    answered_items: List[int],
                    confirmed_mask: Optional[np.ndarray] = None) -> Tuple[int, float]:
        if confirmed_mask is None:
            confirmed_mask = np.zeros(N_ATTRS, dtype=bool)

        answered_set = set(answered_items)
        candidate_items = [i for i in range(self.n_items) if i not in answered_set]

        if not candidate_items:
            return -1, 0.0

        if confirmed_mask.all():
            return -1, 0.0

        if self.strategy == 'uncertainty':
            _, mastery_std = compute_beta_stats(alpha_post, beta_post)
            unconfirmed_std = mastery_std.copy()
            unconfirmed_std[confirmed_mask] = -1
            most_uncertain = int(np.argmax(unconfirmed_std))

            valid_candidates = [
                i for i in candidate_items
                if self.Q[i, most_uncertain] == 1
            ]
            if not valid_candidates:
                valid_candidates = candidate_items

            candidate_gains = []
            for item in valid_candidates[:20]:
                gain = self.compute_item_info_gain(item, alpha_post, beta_post, confirmed_mask)
                candidate_gains.append(gain)

            if candidate_gains:
                best_idx = int(np.argmax(candidate_gains))
                return valid_candidates[best_idx], candidate_gains[best_idx]
            return valid_candidates[0], 0.0

        else:
            candidate_gains = []
            for item in candidate_items:
                gain = self.compute_item_info_gain(item, alpha_post, beta_post, confirmed_mask)
                candidate_gains.append(gain)

            if not candidate_gains:
                return -1, 0.0

            best_idx = int(np.argmax(candidate_gains))
            best_gain = candidate_gains[best_idx]

            if best_gain < 1e-8:
                for item in candidate_items:
                    q_vec = self.Q[item]
                    if (~confirmed_mask & q_vec.astype(bool)).any():
                        gain = self.compute_item_info_gain(item, alpha_post, beta_post, confirmed_mask)
                        candidate_gains[candidate_items.index(item)] = gain
                best_idx = int(np.argmax(candidate_gains))
                best_gain = candidate_gains[best_idx]

            return candidate_items[best_idx], best_gain


@dataclass
class AssessmentStep:
    """单步评估记录"""
    step: int
    item_idx: int
    response: int
    mastery_mean: np.ndarray
    mastery_std: np.ndarray
    confirmed_mask: Optional[np.ndarray] = None
    matched_students: Optional[List[int]] = None
    matched_scores: Optional[List[float]] = None
    info_gain: float = 0.0


@dataclass
class AssessmentResult:
    """评估结果"""
    final_mastery: np.ndarray
    final_confidence: np.ndarray
    confirmed_mask: np.ndarray
    history: List[AssessmentStep]
    matched_students: List[int]
    matched_scores: List[float]
    item_route: List[int]
    n_items_used: int
    converged: bool


@dataclass
class RelationEvidence:
    """单条维度关系证据

    从一次自适应评估中提取的 (i→j) 关系样本:
      source_mastered=True 的前提下, target_mastered 是否成立
    """
    source_dim: int
    target_dim: int
    source_mastered: bool
    target_mastered: bool
    weight: float


class RelationSampleCollector:
    """关系样本采集器

    从自适应评估结果中提取有价值的维度关系证据。
    只有源维度/目标维度都"可靠估计"时才采集。
    """

    def __init__(self,
                 mastery_threshold: float = 0.5,
                 confidence_threshold: float = 0.6):
        self.mastery_threshold = mastery_threshold
        self.confidence_threshold = confidence_threshold

    def extract(self,
                mastery_mean: np.ndarray,
                mastery_std: np.ndarray) -> List[RelationEvidence]:
        """从单次评估结果提取 relation 证据

        参数:
            mastery_mean: (6,) 最终掌握度均值
            mastery_std: (6,) 最终后验标准差

        返回:
            evidence_list: 所有可用的关系证据
        """
        confidence = 1.0 - 2.0 * mastery_std
        dim_confident = confidence >= self.confidence_threshold
        dim_mastered = mastery_mean >= self.mastery_threshold

        evidence = []
        for i in range(N_ATTRS):
            if not dim_confident[i] or not dim_mastered[i]:
                continue
            for j in range(N_ATTRS):
                if i == j:
                    continue
                if not dim_confident[j]:
                    continue
                w = float(confidence[i] * confidence[j])
                evidence.append(RelationEvidence(
                    source_dim=i,
                    target_dim=j,
                    source_mastered=True,
                    target_mastered=bool(dim_mastered[j]),
                    weight=w
                ))

        return evidence


class IncrementalRelationUpdater:
    """增量式 relation matrix 更新器

    维护 (6,6) 的 Beta(alpha,beta) 后验。
    每次新证据到达 → alpha/success 或 beta/failure 加权重 → 重新计算 relation_matrix。
    实现 "自适应评估→提取关系证据→更新关系矩阵→下一轮更准" 的闭环。
    """

    def __init__(self,
                 alpha_prior: float = 2.0,
                 beta_prior: float = 2.0,
                 save_dir: Optional[Path] = None):
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.save_dir = save_dir

        self.success_counts = np.zeros((N_ATTRS, N_ATTRS))
        self.failure_counts = np.zeros((N_ATTRS, N_ATTRS))
        self._total_evidence = 0

    def load_from_counts(self,
                         success_counts: np.ndarray,
                         failure_counts: np.ndarray):
        """从累计计数矩阵加载"""
        self.success_counts = success_counts.copy()
        self.failure_counts = failure_counts.copy()
        self._total_evidence = int(success_counts.sum() + failure_counts.sum())

    def load_from_inferrer(self, inferrer) -> int:
        """从 BloomRelationInferrer 加载初始样本"""
        for i in range(N_ATTRS):
            for j in range(N_ATTRS):
                if i != j:
                    self.success_counts[i, j] = inferrer.sample_counts[i, j, 0]
                    self.failure_counts[i, j] = inferrer.sample_counts[i, j, 1]
        self._total_evidence = int(self.success_counts.sum() + self.failure_counts.sum())
        return self._total_evidence

    def load_from_file(self, path: Path) -> int:
        """从文件恢复（需要 relation_sample_counts.npy）"""
        data = np.load(str(path))
        if data.ndim == 3 and data.shape[-1] == 2:
            self.success_counts = data[:, :, 0].copy()
            self.failure_counts = data[:, :, 1].copy()
        else:
            self.success_counts = data[..., 0].copy()
            self.failure_counts = data[..., 1].copy()
        self._total_evidence = int(self.success_counts.sum() + self.failure_counts.sum())
        return self._total_evidence

    def add_evidence(self, evidence: List[RelationEvidence]):
        """添一批新证据并更新累计计数"""
        for e in evidence:
            if e.source_mastered:
                if e.target_mastered:
                    self.success_counts[e.source_dim, e.target_dim] += e.weight
                else:
                    self.failure_counts[e.source_dim, e.target_dim] += e.weight
        self._total_evidence += len(evidence)

    def compute_relation_matrix(self) -> Tuple[np.ndarray, np.ndarray]:
        """计算当前 relation_matrix + confidence_matrix"""
        rel = np.zeros((N_ATTRS, N_ATTRS))
        conf = np.zeros((N_ATTRS, N_ATTRS))

        for i in range(N_ATTRS):
            for j in range(N_ATTRS):
                if i == j:
                    rel[i, j] = 1.0
                    conf[i, j] = 1.0
                else:
                    s = self.success_counts[i, j]
                    f = self.failure_counts[i, j]
                    alpha = self.alpha_prior + s
                    beta = self.beta_prior + f
                    mean = alpha / (alpha + beta)
                    var = (alpha * beta) / ((alpha + beta) ** 2 * (alpha + beta + 1))
                    std = np.sqrt(var) if var > 0 else 0.0
                    rel[i, j] = mean
                    conf[i, j] = 1.0 - 2.0 * std

        return rel, conf

    def get_bottleneck_report(self) -> List[Dict]:
        """返回当前关系矩阵的"瓶颈"列表（低置信度 / 小样本的 pair）"""
        rel, conf = self.compute_relation_matrix()
        bottlenecks = []
        for i in range(N_ATTRS):
            for j in range(N_ATTRS):
                if i != j:
                    n = self.success_counts[i, j] + self.failure_counts[i, j]
                    if conf[i, j] < 0.6 or n < 10:
                        bottlenecks.append({
                            'from': BLOOM_ATTRS_CN[i],
                            'to': BLOOM_ATTRS_CN[j],
                            'prob': float(rel[i, j]),
                            'confidence': float(conf[i, j]),
                            'samples': int(n)
                        })
        return bottlenecks

    def save(self, output_dir: Path):
        """保存累计样本和更新后的矩阵到 outputs/"""
        counts = np.stack([self.success_counts, self.failure_counts], axis=-1)
        np.save(output_dir / 'relation_sample_counts.npy', counts)

        rel, conf = self.compute_relation_matrix()
        np.save(output_dir / 'bloom_relation_matrix.npy', rel)
        np.save(output_dir / 'bloom_relation_confidence.npy', conf)


class AssessmentConductor:
    """评估编排器 (v2)

    改进:
      - 自适应初始题: 选 relation 置信度最高的维度上的题目
      - 动态 CF 权重: cf_alpha = base * mean_similarity
      - 贝叶斯 CF: 伪观测更新 Beta 后验
      - 阶段性确认: 每个维度独立检查，未确认的维度继续出题
      - 多策略初始题选择: 'reliable'(可靠维度) / 'extremes'(难易交替) / 'balanced'(均衡)
    """

    def __init__(self,
                 Q: np.ndarray,
                 relation_matrix: np.ndarray,
                 historical_mastery: np.ndarray,
                 historical_ids: Optional[List[str]] = None,
                 alpha_prior: float = 2.0,
                 beta_prior: float = 2.0,
                 threshold_std: float = 0.15,
                 max_items: int = 7,
                 cf_top_k: int = 5,
                 cf_base_alpha: float = 0.3,
                 item_strategy: str = 'info_gain',
                 initial_item_indices: Optional[List[int]] = None,
                 min_items_before_confirm: int = 3,
                 initial_strategy: str = 'reliable',
                 item_difficulty: Optional[np.ndarray] = None):
        self.Q = Q
        self.relation_matrix = relation_matrix
        self.historical_mastery = historical_mastery
        self.historical_ids = historical_ids
        self.alpha_prior = alpha_prior
        self.beta_prior = beta_prior
        self.threshold_std = threshold_std
        self.max_items = max_items
        self.cf_top_k = cf_top_k
        self.cf_base_alpha = cf_base_alpha
        self.item_strategy = item_strategy
        self.initial_item_indices = initial_item_indices
        self.min_items_before_confirm = min_items_before_confirm
        self.initial_strategy = initial_strategy
        self.item_difficulty = item_difficulty

        self.estimator = RapidMasteryEstimator(
            relation_matrix=relation_matrix,
            alpha_prior=alpha_prior,
            beta_prior=beta_prior
        )
        self.cf_matcher = CollaborativeFilterMatcher(
            historical_mastery=historical_mastery,
            historical_ids=historical_ids,
            top_k=cf_top_k,
            base_alpha=cf_base_alpha
        )
        self.item_selector = AdaptiveItemSelector(
            Q=Q,
            strategy=item_strategy
        )

    def _select_initial_items(self, n: int = 2) -> List[int]:
        """多策略初始题选择

        支持三种策略:
          'reliable' (默认): 基于 relation_matrix 行均值选最可靠维度的题
          'extremes':       按难度排序，选最简→最难→次简→次难...交替
          'balanced':       一个覆盖少维度(易) + 一个覆盖多维度(难)，取 IRT 均衡
        """
        if self.initial_item_indices is not None and len(self.initial_item_indices) >= n:
            return self.initial_item_indices[:n]

        if self.initial_strategy == 'reliable':
            return self._select_initial_reliable(n)
        elif self.initial_strategy == 'extremes':
            return self._select_initial_extremes(n)
        elif self.initial_strategy == 'balanced':
            return self._select_initial_balanced(n)
        else:
            return self._select_initial_reliable(n)

    def _select_initial_reliable(self, n: int) -> List[int]:
        """基于 relation_matrix 行均值选最可靠维度的题"""
        row_means = np.mean(self.relation_matrix, axis=1)
        dim_reliability = np.argsort(row_means)[::-1]

        selected = []
        covered = np.zeros(N_ATTRS, dtype=bool)

        for dim in dim_reliability:
            if len(selected) >= n:
                break
            if covered[dim]:
                continue
            best_item = -1
            best_extra = -1
            for item in range(self.Q.shape[0]):
                if item in selected:
                    continue
                q_vec = self.Q[item]
                if q_vec[dim] == 1:
                    extra = (~covered & q_vec.astype(bool)).sum()
                    if extra > best_extra:
                        best_extra = extra
                        best_item = item
            if best_item != -1:
                selected.append(best_item)
                covered = covered | self.Q[best_item].astype(bool)

        while len(selected) < n:
            for item in range(self.Q.shape[0]):
                if item not in selected:
                    selected.append(item)
                    break
            else:
                break

        return selected

    def _select_initial_extremes(self, n: int) -> List[int]:
        """难易交替: 按难度排序，选最简→最难→次简→次难...
        
        难度由 item_difficulty 定义 (值越大越难, 用正确率的补数或 IRT b)。
        若未提供 difficulty，按 Q 覆盖维度数排序。
        """
        if self.item_difficulty is not None:
            diff = self.item_difficulty
        else:
            diff = self.Q.sum(axis=1).astype(float)

        order = np.argsort(diff)
        n_total = len(order)

        selected = []
        used = set()

        for i in range((n + 1) // 2):
            easy_idx = i
            while easy_idx < n_total and order[easy_idx] in used:
                easy_idx += 1
            if easy_idx < n_total:
                selected.append(order[easy_idx])
                used.add(order[easy_idx])

            if len(selected) >= n:
                break

            hard_idx = n_total - 1 - i
            while hard_idx >= 0 and order[hard_idx] in used:
                hard_idx -= 1
            if hard_idx >= 0:
                selected.append(order[hard_idx])
                used.add(order[hard_idx])

            if len(selected) >= n:
                break

        while len(selected) < n:
            for item in range(self.Q.shape[0]):
                if item not in selected:
                    selected.append(item)
                    break
            else:
                break

        return selected

    def _select_initial_balanced(self, n: int) -> List[int]:
        """均衡策略: 一个覆盖少维度(易) + 一个覆盖多维度(难)

        用 Q 覆盖维度数 + item_difficulty 综合选择，
        确保两题覆盖的维度尽量不重叠。
        """
        if self.item_difficulty is not None:
            diff = self.item_difficulty
        else:
            diff = self.Q.sum(axis=1).astype(float)

        n_dims = self.Q.sum(axis=1)

        selected = []
        covered = np.zeros(N_ATTRS, dtype=bool)

        easy_candidates = np.where(n_dims <= n_dims.min() + 1)[0]
        if len(easy_candidates) > 1 and self.item_difficulty is not None:
            easy_candidates = easy_candidates[np.argsort(diff[easy_candidates])]

        best_easy = -1
        best_new = -1
        for item in easy_candidates:
            q_vec = self.Q[item]
            new_cover = q_vec.sum()
            if new_cover > best_new:
                best_new = new_cover
                best_easy = item
        if best_easy != -1:
            selected.append(best_easy)
            covered = covered | self.Q[best_easy].astype(bool)

        hard_candidates = np.where(n_dims >= n_dims.max() - 1)[0]
        if len(hard_candidates) > 1 and self.item_difficulty is not None:
            hard_candidates = hard_candidates[np.argsort(diff[hard_candidates])[::-1]]

        best_hard = -1
        best_extra = -1
        for item in hard_candidates:
            if item in selected:
                continue
            q_vec = self.Q[item]
            extra = (~covered & q_vec.astype(bool)).sum()
            if extra > best_extra:
                best_extra = extra
                best_hard = item
        if best_hard != -1:
            selected.append(best_hard)

        while len(selected) < n:
            for item in range(self.Q.shape[0]):
                if item not in selected:
                    selected.append(item)
                    break
            else:
                break

        return selected

    def _simulate_response(self, student_idx: int, item_idx: int,
                           responses_matrix: np.ndarray,
                           response_student_ids: Optional[List[str]] = None) -> int:
        if response_student_ids is not None:
            sid = f"student_{student_idx:03d}"
            idx = response_student_ids.index(sid) if sid in response_student_ids else student_idx
        else:
            idx = student_idx
        return int(responses_matrix[idx, item_idx])

    def run_assessment(self,
                       student_idx: int,
                       responses_matrix: np.ndarray,
                       response_student_ids: Optional[List[str]] = None,
                       verbose: bool = True) -> AssessmentResult:
        history: List[AssessmentStep] = []

        initial_items = self._select_initial_items(2)

        answered_items: List[int] = []
        responses_list: List[int] = []
        for item in initial_items:
            resp = self._simulate_response(student_idx, item, responses_matrix, response_student_ids)
            answered_items.append(item)
            responses_list.append(resp)

        mastery_mean, mastery_std, alpha_post, beta_post = self.estimator.estimate(
            np.array(answered_items), np.array(responses_list), self.Q
        )

        matched_indices, matched_scores, cf_mastery = self.cf_matcher.find_similar(mastery_mean)

        alpha_post, beta_post = self.cf_matcher.get_bayesian_update(
            matched_indices, matched_scores, alpha_post, beta_post
        )
        mastery_mean, mastery_std = compute_beta_stats(alpha_post, beta_post)

        if len(answered_items) >= self.min_items_before_confirm:
            confirmed_mask = mastery_std < self.threshold_std
        else:
            confirmed_mask = np.zeros(N_ATTRS, dtype=bool)

        history.append(AssessmentStep(
            step=0, item_idx=-1, response=-1,
            mastery_mean=mastery_mean.copy(),
            mastery_std=mastery_std.copy(),
            confirmed_mask=confirmed_mask.copy(),
            matched_students=[int(i) for i in matched_indices],
            matched_scores=[float(s) for s in matched_scores]
        ))

        if verbose:
            print(f"\n  [初始估计] 基于 {len(answered_items)} 题 ({self.initial_strategy}) + 贝叶斯CF修正:")
            init_diff = self.item_difficulty[initial_items] if self.item_difficulty is not None else None
            if init_diff is not None:
                diff_str = ", ".join(f"#{i}(d={init_diff[j]:.2f})" for j, i in enumerate(initial_items))
                print(f"  初始题: {diff_str}")
            else:
                print(f"  初始题: {[int(i) for i in initial_items]}")
            for k in range(N_ATTRS):
                print(f"    {BLOOM_ATTRS_CN[k]}: 均值={mastery_mean[k]:.3f}, 标准差={mastery_std[k]:.3f}")
            print(f"  相似学生: {[str(m) for m in matched_indices]}")
            print(f"  相似度: {[f'{s:.3f}' for s in matched_scores]}")
            print(f"  (需满足 min_items={self.min_items_before_confirm} 后才检查确认)")

        for step in range(1, self.max_items - 1):
            if confirmed_mask.all():
                if verbose:
                    print(f"\n  [步骤 {step}] 全部 6 维度已确认，提前终止")
                break

            can_select = len(answered_items) < self.max_items
            if not can_select:
                break

            best_item, info_gain = self.item_selector.select_item(
                alpha_post, beta_post, answered_items, confirmed_mask
            )

            if best_item == -1:
                if verbose:
                    print(f"\n  [步骤 {step}] 无可用题目，终止")
                break

            resp = self._simulate_response(student_idx, best_item, responses_matrix, response_student_ids)
            answered_items.append(best_item)
            responses_list.append(resp)

            mastery_mean, mastery_std, alpha_post, beta_post = self.estimator.update_with_new_response(
                alpha_post, beta_post, best_item, resp, self.Q
            )

            if step % 2 == 0 or step == self.max_items - 1 or info_gain < 0.01:
                cf_indices, cf_scores, cf_mastery = self.cf_matcher.find_similar(mastery_mean)
                alpha_post, beta_post = self.cf_matcher.get_bayesian_update(
                    cf_indices, cf_scores, alpha_post, beta_post
                )
                mastery_mean, mastery_std = compute_beta_stats(alpha_post, beta_post)

            if len(answered_items) >= self.min_items_before_confirm:
                confirmed_mask = mastery_std < self.threshold_std
            else:
                confirmed_mask = np.zeros(N_ATTRS, dtype=bool)

            history.append(AssessmentStep(
                step=step, item_idx=best_item, response=resp,
                mastery_mean=mastery_mean.copy(),
                mastery_std=mastery_std.copy(),
                confirmed_mask=confirmed_mask.copy(),
                info_gain=info_gain
            ))

            if verbose:
                n_conf = confirmed_mask.sum()
                dim_str = " [" + ",".join(
                    "Y" if confirmed_mask[k] else BLOOM_ATTRS_CN[k][0]
                    for k in range(N_ATTRS)
                ) + "]"
                print(f"\n  [步骤 {step}] 出题#{best_item} 答对={resp} "
                      f"信息增益={info_gain:.4f} {dim_str}")
                for k in range(N_ATTRS):
                    ck = "[Y]" if confirmed_mask[k] else "[ ]"
                    print(f"    {ck} {BLOOM_ATTRS_CN[k]}: 均值={mastery_mean[k]:.3f}, 标准差={mastery_std[k]:.3f}")
                print(f"  已确认: {n_conf}/6 维度")

        final_mastery = mastery_mean
        final_confidence = 1.0 - 2.0 * mastery_std

        if len(answered_items) >= self.min_items_before_confirm:
            confirmed_mask = mastery_std < self.threshold_std
        else:
            confirmed_mask = np.zeros(N_ATTRS, dtype=bool)

        result = AssessmentResult(
            final_mastery=final_mastery,
            final_confidence=np.clip(final_confidence, 0, 1),
            confirmed_mask=confirmed_mask,
            history=history,
            matched_students=[int(i) for i in matched_indices],
            matched_scores=[float(s) for s in matched_scores],
            item_route=answered_items,
            n_items_used=len(answered_items),
            converged=confirmed_mask.all()
        )

        return result


def run_full_pipeline(student_idx: int = 0,
                      max_items: int = 7,
                      threshold_std: float = 0.15,
                      save_results: bool = True,
                      initial_strategy: str = 'reliable',
                      update_relation: bool = False):
    print("=" * 65)
    print("   自适应 Bloom 维度评估系统 (D+C 混合方案 v2)")
    if update_relation:
        print("   [闭环模式: 评估后增量更新 relation_matrix]")
    print("=" * 65)

    project_root = get_project_root()
    output_dir = project_root / 'outputs'

    print("\n[加载数据] ...")
    mastery_path = output_dir / 'neuralcdm_mastery_prob.csv'
    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = output_dir / 'q_matrix_110.npy'
    rel_path = output_dir / 'bloom_relation_matrix.npy'

    mastery_df = pd.read_csv(mastery_path)
    historical_mastery = mastery_df[BLOOM_ATTRS].values
    historical_ids = mastery_df['student_id'].tolist()

    resp_df = pd.read_csv(resp_path)
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses_matrix = resp_df[item_ids].values
    response_student_ids = resp_df['student_id'].tolist()

    Q = np.load(q_path)
    relation_matrix = np.load(rel_path)

    item_difficulty = 1.0 - responses_matrix.mean(axis=0)

    print(f"  历史学生数: {historical_mastery.shape[0]}")
    print(f"  题库题数:   {Q.shape[0]}")
    print(f"  维度数:     {N_ATTRS}")
    print(f"  评估学生:   student_{student_idx:03d}")
    print(f"  初始策略:   {initial_strategy}")
    if update_relation:
        print(f"  闭环更新:   relation_matrix 增量改善")

    if student_idx >= len(response_student_ids):
        print(f"  错误: student_idx={student_idx} 超出范围 (0~{len(response_student_ids)-1})")
        return

    strategy_labels = {
        'reliable': '最可靠维度',
        'extremes': '难易交替(最简→最难)',
        'balanced': '均衡(少维+多维)'
    }

    relation_updater = None
    if update_relation:
        from cdm.bloom_relation_inference import BloomRelationInferrer

        relation_updater = IncrementalRelationUpdater(
            alpha_prior=2.0, beta_prior=2.0, save_dir=output_dir
        )

        counts_path = output_dir / 'relation_sample_counts.npy'
        if counts_path.exists():
            n_prev = relation_updater.load_from_file(counts_path)
            print(f"  已有累计样本: {n_prev} 条")
        else:
            inferrer = BloomRelationInferrer(alpha_prior=2.0, beta_prior=2.0, min_samples=5)
            inferrer.infer_relations(historical_mastery, responses_matrix, Q)
            n_init = relation_updater.load_from_inferrer(inferrer)
            print(f"  已从历史数据初始化: {n_init} 条累计样本")

        bottlenecks_before = relation_updater.get_bottleneck_report()
        if bottlenecks_before:
            print(f"  当前瓶颈关系对: {len(bottlenecks_before)} 个")
            for b in bottlenecks_before[:3]:
                print(f"    {b['from']}->{b['to']}: P={b['prob']:.3f}, "
                      f"conf={b['confidence']:.3f}, n={b['samples']}")

    conductor = AssessmentConductor(
        Q=Q,
        relation_matrix=relation_matrix,
        historical_mastery=historical_mastery,
        historical_ids=historical_ids,
        threshold_std=threshold_std,
        max_items=max_items,
        cf_top_k=5,
        cf_base_alpha=0.3,
        item_strategy='info_gain',
        min_items_before_confirm=3,
        initial_strategy=initial_strategy,
        item_difficulty=item_difficulty
    )

    print(f"\n{'='*65}")
    print(f"  开始评估：学生 student_{student_idx:03d}")
    label = strategy_labels.get(initial_strategy, initial_strategy)
    print(f"  策略: {label}初始题 → 贝叶斯CF → 阶段性确认 → 信息增益出题")
    print(f"  最大题数: {max_items}, 确认阈值: {threshold_std}")
    print(f"{'='*65}")

    result = conductor.run_assessment(
        student_idx=student_idx,
        responses_matrix=responses_matrix,
        response_student_ids=response_student_ids,
        verbose=True
    )

    if update_relation and relation_updater is not None:
        collector = RelationSampleCollector(
            mastery_threshold=0.5, confidence_threshold=0.6
        )

        mastery_final = np.asarray(result.final_mastery).ravel()
        confidence_final = np.asarray(result.final_confidence).ravel()
        std_final = (1.0 - confidence_final) / 2.0
        evidence = collector.extract(mastery_final, std_final)

        relation_updater.add_evidence(evidence)
        relation_updater.save(output_dir)

        bottlenecks_after = relation_updater.get_bottleneck_report()
        print(f"\n  [relation 闭环]")
        print(f"   本次新增证据: {len(evidence)} 条")
        print(f"   累计总样本: {relation_updater._total_evidence} 条")
        print(f"   瓶颈关系对: {len(bottlenecks_before)}→{len(bottlenecks_after)} 个")
        if bottlenecks_before and bottlenecks_after:
            still_bottleneck = {b['from'] + '->' + b['to'] for b in bottlenecks_after}
            fixed = [b for b in bottlenecks_before
                     if b['from'] + '->' + b['to'] not in still_bottleneck]
            if fixed:
                for b in fixed:
                    print(f"   已改善: {b['from']}->{b['to']} (此前 conf={b['confidence']:.3f})")

    print(f"\n{'='*65}")
    print("  评估结果")
    print(f"{'='*65}")
    print(f"\n  最终掌握度 (实际做题 {result.n_items_used} 题):")
    print(f"  {'维度':<10} {'掌握度':<10} {'置信度':<10} {'确认':<10}")
    print(f"  {'-'*40}")
    for k in range(N_ATTRS):
        ck = "[Y]" if result.confirmed_mask[k] else "[ ]"
        print(f"  {BLOOM_ATTRS_CN[k]:<10} {result.final_mastery[k]:<10.3f} {result.final_confidence[k]:<10.3f} {ck:<10}")

    print(f"\n  题目路径: {[int(i) for i in result.item_route]}")
    print(f"  匹配学生: {result.matched_students}")
    print(f"  匹配相似度: {[f'{s:.3f}' for s in result.matched_scores]}")
    print(f"  确认维度: {result.confirmed_mask.sum()}/6")
    print(f"  全部确认: {'是' if result.converged else '否'}")

    true_mastery = historical_mastery[student_idx]
    print(f"\n  对比真实掌握度:")
    print(f"  {'维度':<10} {'评估值':<10} {'真实值':<10} {'误差':<10} {'确认':<10}")
    print(f"  {'-'*50}")
    for k in range(N_ATTRS):
        err = abs(result.final_mastery[k] - true_mastery[k])
        ck = "[Y]" if result.confirmed_mask[k] else "[ ]"
        print(f"  {BLOOM_ATTRS_CN[k]:<10} {result.final_mastery[k]:<10.3f} {true_mastery[k]:<10.3f} {err:<10.3f} {ck:<10}")

    mae = np.mean(np.abs(result.final_mastery - true_mastery))
    rmse = np.sqrt(np.mean((result.final_mastery - true_mastery) ** 2))

    confirmed_mae = np.mean(np.abs(result.final_mastery[result.confirmed_mask] - true_mastery[result.confirmed_mask])) if result.confirmed_mask.any() else float('nan')
    print(f"\n  MAE(全部) = {mae:.4f}, MAE(已确认维度) = {confirmed_mae:.4f}, RMSE = {rmse:.4f}")

    if save_results:
        output_dir = project_root / 'outputs'
        output_dir.mkdir(exist_ok=True)

        def _convert(v):
            if isinstance(v, (np.ndarray, list)):
                return [_convert(x) for x in v]
            if isinstance(v, (np.bool_,)):
                return bool(v)
            if isinstance(v, (np.integer,)):
                return int(v)
            if isinstance(v, (np.floating,)):
                return float(v)
            return v

        result_dict = {
            'student_idx': student_idx,
            'final_mastery': _convert(result.final_mastery.tolist()),
            'final_confidence': _convert(result.final_confidence.tolist()),
            'confirmed_mask': _convert(result.confirmed_mask.tolist()),
            'true_mastery': _convert(true_mastery.tolist()),
            'mae': float(mae),
            'confirmed_mae': float(confirmed_mae),
            'rmse': float(rmse),
            'item_route': _convert(result.item_route),
            'n_items_used': int(result.n_items_used),
            'converged': bool(result.converged),
            'matched_students': _convert(result.matched_students),
            'matched_scores': _convert(result.matched_scores),
            'threshold_std': float(threshold_std),
            'max_items': int(max_items),
            'history': [
                {
                    'step': int(h.step),
                    'item_idx': int(h.item_idx),
                    'response': int(h.response),
                    'mastery_mean': _convert(h.mastery_mean.tolist()),
                    'mastery_std': _convert(h.mastery_std.tolist()),
                    'confirmed_mask': _convert(h.confirmed_mask.tolist()) if h.confirmed_mask is not None else None,
                    'matched_students': _convert(h.matched_students) if h.matched_students else None,
                    'matched_scores': _convert(h.matched_scores) if h.matched_scores else None,
                    'info_gain': float(h.info_gain)
                }
                for h in result.history
            ]
        }

        save_path = output_dir / f'adaptive_assessment_student_{student_idx:03d}.json'
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, ensure_ascii=False, indent=2)
        print(f"\n  已保存评估结果: {save_path}")

        mastery_csv = pd.DataFrame([result.final_mastery], columns=BLOOM_ATTRS)
        mastery_csv.insert(0, 'student_id', f'student_{student_idx:03d}')
        for k, attr in enumerate(BLOOM_ATTRS):
            mastery_csv[f'{attr}_confirmed'] = result.confirmed_mask[k]
        mastery_csv['converged'] = result.converged
        mastery_csv['n_items_used'] = result.n_items_used
        mastery_csv['mae'] = mae
        mastery_csv['rmse'] = rmse

        csv_path = output_dir / f'adaptive_assessment_results.csv'
        if csv_path.exists():
            existing = pd.read_csv(csv_path)
            combined = pd.concat([existing, mastery_csv], ignore_index=True)
            combined.to_csv(csv_path, index=False)
        else:
            mastery_csv.to_csv(csv_path, index=False)
        print(f"  已保存结果汇总: {csv_path}")

    print(f"\n{'='*65}")
    print("  评估完成")
    print(f"{'='*65}")

    return result


def run_batch_evaluation(max_items: int = 7,
                         threshold_std: float = 0.15,
                         n_students: int = 10,
                         initial_strategy: str = 'reliable'):
    print("=" * 65)
    print("   批量自适应评估")
    print("=" * 65)

    project_root = get_project_root()

    mastery_df = pd.read_csv(project_root / 'outputs' / 'neuralcdm_mastery_prob.csv')
    historical_mastery = mastery_df[BLOOM_ATTRS].values
    historical_ids = mastery_df['student_id'].tolist()

    resp_df = pd.read_csv(project_root / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    responses_matrix = resp_df[item_ids].values
    response_student_ids = resp_df['student_id'].tolist()

    Q = np.load(project_root / 'outputs' / 'q_matrix_110.npy')
    relation_matrix = np.load(project_root / 'outputs' / 'bloom_relation_matrix.npy')

    item_difficulty = 1.0 - responses_matrix.mean(axis=0)

    all_results = []
    maes = []
    rmses = []
    all_confirmed_masks = []

    n_students = min(n_students, len(response_student_ids))

    conductor = AssessmentConductor(
        Q=Q,
        relation_matrix=relation_matrix,
        historical_mastery=historical_mastery,
        historical_ids=historical_ids,
        threshold_std=threshold_std,
        max_items=max_items,
        cf_top_k=5,
        cf_base_alpha=0.3,
        item_strategy='info_gain',
        min_items_before_confirm=3,
        initial_strategy=initial_strategy,
        item_difficulty=item_difficulty
    )

    for idx in range(n_students):
        result = conductor.run_assessment(
            student_idx=idx,
            responses_matrix=responses_matrix,
            response_student_ids=response_student_ids,
            verbose=False
        )

        true_mastery = historical_mastery[idx]
        mae_val = float(np.mean(np.abs(result.final_mastery - true_mastery)))
        rmse_val = float(np.sqrt(np.mean((result.final_mastery - true_mastery) ** 2)))
        maes.append(mae_val)
        rmses.append(rmse_val)
        all_confirmed_masks.append(result.confirmed_mask)

        all_results.append({
            'student_idx': idx,
            'mae': mae_val,
            'rmse': rmse_val,
            'n_items': result.n_items_used,
            'converged': result.converged,
            'n_confirmed': int(result.confirmed_mask.sum())
        })

        if (idx + 1) % 5 == 0:
            print(f"  已完成 {idx+1}/{n_students} 个学生")

    avg_confirmed = np.mean([m.sum() for m in all_confirmed_masks])
    per_dim_confirmed = np.sum(all_confirmed_masks, axis=0)
    conf_rates = per_dim_confirmed / n_students * 100

    print(f"\n{'='*65}")
    print("  批量评估汇总")
    print(f"{'='*65}")
    print(f"  学生数: {n_students}")
    print(f"  平均 MAE: {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    print(f"  平均 RMSE: {np.mean(rmses):.4f} ± {np.std(rmses):.4f}")
    print(f"  平均做题数: {np.mean([r['n_items'] for r in all_results]):.2f}")
    print(f"  平均确认维度: {avg_confirmed:.1f}/6")
    print(f"  全确认率: {sum(r['converged'] for r in all_results) / len(all_results) * 100:.1f}%")
    print(f"\n  各维度确认率:")
    for k in range(N_ATTRS):
        print(f"    {BLOOM_ATTRS_CN[k]}: {conf_rates[k]:.0f}%")

    summary_df = pd.DataFrame(all_results)
    summary_path = project_root / 'outputs' / 'adaptive_batch_summary.csv'
    summary_df.to_csv(summary_path, index=False)
    print(f"\n  已保存批量结果: {summary_path}")

    return all_results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='自适应 Bloom 维度评估系统 v2')
    parser.add_argument('--student-idx', type=int, default=0,
                        help='评估的学生索引 (默认 0)')
    parser.add_argument('--max-items', type=int, default=7,
                        help='最大出题数 (默认 7)')
    parser.add_argument('--threshold', type=float, default=0.15,
                        help='确认阈值-后验标准差 (默认 0.15)')
    parser.add_argument('--batch', type=int, default=0,
                        help='批量评估学生数 (默认 0 = 单学生)')
    parser.add_argument('--no-save', action='store_true',
                        help='不保存结果')
    parser.add_argument('--update-relation', action='store_true',
                        help='闭环模式: 评估后增量更新 relation_matrix')
    parser.add_argument('--initial-strategy', type=str, default='reliable',
                        choices=['reliable', 'extremes', 'balanced'],
                        help='初始题策略: reliable(可靠维度), extremes(难易交替), balanced(均衡)')

    args = parser.parse_args()

    if args.batch > 0:
        run_batch_evaluation(
            max_items=args.max_items,
            threshold_std=args.threshold,
            n_students=args.batch,
            initial_strategy=args.initial_strategy
        )
    else:
        run_full_pipeline(
            student_idx=args.student_idx,
            max_items=args.max_items,
            threshold_std=args.threshold,
            save_results=not args.no_save,
            initial_strategy=args.initial_strategy,
            update_relation=args.update_relation
        )
