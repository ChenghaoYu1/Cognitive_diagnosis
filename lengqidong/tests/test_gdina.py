"""
G-DINA模型单元测试
==================
测试约简映射和EM训练。
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cdm.gdina import (
    generate_all_patterns,
    build_reduced_mapping,
    em_train_gdina,
    compute_pred_prob
)


class TestReducedMapping:
    """测试约简映射构建"""

    def test_single_attribute(self):
        """单属性题目：2种约简模式"""
        Q = np.array([[1, 0, 0]])  # 只要求属性0
        maps, sizes = build_reduced_mapping(Q, 3)

        assert sizes[0] == 2  # 2^1 = 2种模式

    def test_two_attributes(self):
        """双属性题目：4种约简模式"""
        Q = np.array([[1, 1, 0]])  # 要求属性0和1
        maps, sizes = build_reduced_mapping(Q, 3)

        assert sizes[0] == 4  # 2^2 = 4种模式

    def test_no_attributes(self):
        """无属性要求的题目：1种模式"""
        Q = np.array([[0, 0, 0]])
        maps, sizes = build_reduced_mapping(Q, 3)

        assert sizes[0] == 1

    def test_mapping_values(self):
        """映射值应在有效范围内"""
        Q = np.array([[1, 0, 1]])
        maps, sizes = build_reduced_mapping(Q, 3)

        for j in range(len(Q)):
            assert np.all(maps[j] >= 0)
            assert np.all(maps[j] < sizes[j])


class TestEMTrainGDINA:
    """测试G-DINA EM训练"""

    def test_convergence(self):
        """G-DINA应能收敛"""
        np.random.seed(42)
        N, J, K = 30, 10, 3

        R = np.random.randint(0, 2, size=(N, J))
        Q = np.random.randint(0, 2, size=(J, K))

        item_params, reduced_maps, pi, mastery = em_train_gdina(R, Q, K)

        assert mastery.shape == (N, K)
        assert len(item_params) == J

    def test_item_params_range(self):
        """题目参数应在[0.01, 0.99]范围内"""
        np.random.seed(42)
        R = np.random.randint(0, 2, size=(20, 5))
        Q = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [0, 1]])

        item_params, reduced_maps, pi, mastery = em_train_gdina(R, Q, 2)

        for params in item_params:
            assert np.all(params >= 0.01)
            assert np.all(params <= 0.99)


class TestComputePredProb:
    """测试预测概率计算"""

    def test_probability_range(self):
        """预测概率应在[0,1]范围内"""
        np.random.seed(42)
        N, J, K = 20, 5, 2

        R = np.random.randint(0, 2, size=(N, J))
        Q = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [0, 1]])

        item_params, reduced_maps, pi, mastery = em_train_gdina(R, Q, K)

        C = 2 ** K
        patterns = generate_all_patterns(K)
        P_item = np.zeros((J, C))
        for j in range(J):
            P_item[j] = item_params[j][reduced_maps[j]]

        # 计算后验
        P1 = np.clip(P_item.T, 1e-6, 1 - 1e-6)
        log_lik = R @ np.log(P1).T + (1 - R) @ np.log(1 - P1).T
        log_post = log_lik + np.log(pi[None, :])
        log_post -= log_post.max(axis=1, keepdims=True)
        post = np.exp(log_post)
        post /= post.sum(axis=1, keepdims=True)

        pred_prob = compute_pred_prob(R, item_params, reduced_maps, post, K)

        assert np.all(pred_prob >= 0)
        assert np.all(pred_prob <= 1)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])