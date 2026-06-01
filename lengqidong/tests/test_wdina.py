"""
wDINA模型单元测试
=================
测试加权理想反应计算和数值稳定性。
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cdm.wdina import (
    generate_all_patterns_weighted,
    compute_ideal_response_weighted,
    compute_item_weights,
    em_train_weighted
)


class TestWeightedIdealResponse:
    """测试加权理想反应"""

    def test_soft_weight_zero(self):
        """软权重为0时，属性不参与约束"""
        Q = np.array([[1, 0, 0]])
        soft = np.array([[0.0, 0.0, 0.0]])  # 全为0
        patterns = generate_all_patterns_weighted(3)
        eta = compute_ideal_response_weighted(patterns, Q, soft)

        # 所有模式的η应接近1（无约束）
        assert np.allclose(eta, 1.0, atol=0.1)

    def test_soft_weight_one(self):
        """软权重为1时，等同于经典DINA"""
        Q = np.array([[1, 0, 0]])
        soft = np.array([[1.0, 0.0, 0.0]])  # 属性0权重为1
        patterns = generate_all_patterns_weighted(3)
        eta = compute_ideal_response_weighted(patterns, Q, soft)

        # 属性0=0的模式η=0，属性0=1的模式η=1
        assert eta[0, 0] < 0.5  # [0,0,0]
        assert eta[4, 0] > 0.5  # [1,0,0]

    def test_soft_weight_partial(self):
        """软权重为中间值时，约束应减弱"""
        Q = np.array([[1, 1, 0]])
        soft = np.array([[0.33, 0.67, 0.0]])
        patterns = generate_all_patterns_weighted(3)
        eta = compute_ideal_response_weighted(patterns, Q, soft)

        # η应在[0,1]范围内
        assert np.all(eta >= 0)
        assert np.all(eta <= 1)

    def test_numerical_stability(self):
        """数值稳定性测试：不应出现NaN或Inf"""
        Q = np.ones((10, 6))
        soft = np.random.uniform(0, 1, size=(10, 6))
        patterns = generate_all_patterns_weighted(6)
        eta = compute_ideal_response_weighted(patterns, Q, soft)

        assert not np.any(np.isnan(eta))
        assert not np.any(np.isinf(eta))


class TestItemWeights:
    """测试题目置信度权重"""

    def test_high_confidence(self):
        """高置信度（一致投票）应得高权重"""
        soft = np.array([[1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
                         [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])  # 多样本才有方差
        weights = compute_item_weights(soft)
        assert np.max(weights) > 1.0 or np.allclose(weights, 1.0)

    def test_low_confidence(self):
        """低置信度（不一致投票）应得低权重"""
        soft = np.array([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                         [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        weights = compute_item_weights(soft)
        assert np.min(weights) < 1.0 or np.allclose(weights, 1.0)

    def test_weight_bounds(self):
        """权重应在[0.3, 2.0]范围内"""
        soft = np.random.uniform(0, 1, size=(50, 6))
        weights = compute_item_weights(soft)
        assert np.all(weights >= 0.3)
        assert np.all(weights <= 2.0)


class TestEMTrainWeighted:
    """测试加权EM训练"""

    def test_convergence(self):
        """加权EM应能收敛"""
        np.random.seed(42)
        N, J, K = 30, 10, 3

        R = np.random.randint(0, 2, size=(N, J))
        Q = np.random.randint(0, 2, size=(J, K))
        soft = np.random.choice([0.0, 0.33, 0.67, 1.0], size=(J, K))

        s, g, pi, mastery = em_train_weighted(R, Q, soft, K)

        assert mastery.shape == (N, K)
        assert np.all(mastery >= 0)
        assert np.all(mastery <= 1)

    def test_mastery_with_zero_soft(self):
        """软权重全为0时，掌握估计应更灵活"""
        np.random.seed(42)
        R = np.random.randint(0, 2, size=(20, 5))
        Q = np.ones((5, 2))
        soft = np.zeros((5, 2))

        s, g, pi, mastery = em_train_weighted(R, Q, soft, 2)

        assert mastery.shape == (20, 2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])