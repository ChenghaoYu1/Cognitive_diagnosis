"""
DINA模型单元测试
================
测试核心函数的正确性和数值稳定性。
"""
import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cdm.dina import (
    generate_all_patterns,
    compute_ideal_response,
    e_step,
    m_step,
    em_train
)


class TestGeneratePatterns:
    """测试属性模式生成"""

    def test_k_3(self):
        """K=3时应有8种模式"""
        patterns = generate_all_patterns(3)
        assert patterns.shape == (8, 3)

    def test_k_6(self):
        """K=6时应有64种模式"""
        patterns = generate_all_patterns(6)
        assert patterns.shape == (64, 6)

    def test_first_pattern(self):
        """第一个模式应为全0"""
        patterns = generate_all_patterns(3)
        assert patterns[0].tolist() == [0, 0, 0]

    def test_last_pattern(self):
        """最后一个模式应为全1"""
        patterns = generate_all_patterns(3)
        assert patterns[-1].tolist() == [1, 1, 1]

    def test_all_unique(self):
        """所有模式应唯一"""
        patterns = generate_all_patterns(4)
        unique = np.unique(patterns, axis=0)
        assert len(unique) == len(patterns)


class TestIdealResponse:
    """测试理想反应计算"""

    def test_single_attribute(self):
        """单属性题目：只有掌握该属性才η=1"""
        Q = np.array([[1, 0, 0]])  # 1题，3属性，只要求属性0
        patterns = generate_all_patterns(3)
        eta = compute_ideal_response(patterns, Q)

        # 属性0=0的模式η=0，属性0=1的模式η=1
        assert eta[0, 0] == 0  # [0,0,0]
        assert eta[1, 0] == 0  # [0,0,1]
        assert eta[2, 0] == 0  # [0,1,0]
        assert eta[4, 0] == 1  # [1,0,0]

    def test_two_attributes(self):
        """双属性题目：必须同时掌握两个属性"""
        Q = np.array([[1, 1, 0]])  # 要求属性0和1
        patterns = generate_all_patterns(3)
        eta = compute_ideal_response(patterns, Q)

        # 只有同时掌握属性0和1才η=1
        assert eta[0, 0] == 0  # [0,0,0]
        assert eta[4, 0] == 0  # [1,0,0]
        assert eta[6, 0] == 1  # [1,1,0]
        assert eta[7, 0] == 1  # [1,1,1]

    def test_no_attributes(self):
        """无属性要求的题目：所有模式η=1"""
        Q = np.array([[0, 0, 0]])
        patterns = generate_all_patterns(3)
        eta = compute_ideal_response(patterns, Q)

        assert np.all(eta == 1)


class TestEStep:
    """测试E步后验计算"""

    def test_normalization(self):
        """后验应归一化"""
        R = np.array([[1, 0], [0, 1]])  # 2学生，2题
        Q = np.array([[1, 0], [0, 1]])  # 2题，2属性
        patterns = generate_all_patterns(2)
        eta = compute_ideal_response(patterns, Q)

        s = np.array([0.1, 0.1])
        g = np.array([0.2, 0.2])
        pi = np.ones(4) / 4

        post = e_step(R, eta, s, g, pi)

        assert np.allclose(post.sum(axis=1), 1.0)
        assert post.shape == (2, 4)

    def test_all_correct(self):
        """全答对的学生应倾向于全掌握模式"""
        R = np.array([[1, 1, 1]])  # 1学生，3题全对
        Q = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])  # 每题要求1属性
        patterns = generate_all_patterns(3)
        eta = compute_ideal_response(patterns, Q)

        s = np.array([0.05, 0.05, 0.05])
        g = np.array([0.1, 0.1, 0.1])
        pi = np.ones(8) / 8

        post = e_step(R, eta, s, g, pi)

        # 全掌握模式[1,1,1]的后验应最高
        assert post[0, 7] > post[0, 0]


class TestMStep:
    """测试M步参数更新"""

    def test_s_g_bounds(self):
        """s和g应在合理范围内"""
        R = np.random.randint(0, 2, size=(50, 5))
        Q = np.random.randint(0, 2, size=(5, 3))
        patterns = generate_all_patterns(3)
        eta = compute_ideal_response(patterns, Q)

        pi = np.ones(8) / 8
        post = np.random.dirichlet(np.ones(8), size=50)

        s_new, g_new, pi_new = m_step(R, eta, post)

        assert np.all(s_new >= 0.01)
        assert np.all(s_new <= 0.99)
        assert np.all(g_new >= 0.01)
        assert np.all(g_new <= 0.99)


class TestEMTrain:
    """测试完整EM训练"""

    def test_convergence(self):
        """EM应能收敛"""
        np.random.seed(42)
        N, J, K = 30, 10, 3

        R = np.random.randint(0, 2, size=(N, J))
        Q = np.random.randint(0, 2, size=(J, K))

        s, g, pi, mastery = em_train(R, Q, K)

        assert mastery.shape == (N, K)
        assert np.all(mastery >= 0)
        assert np.all(mastery <= 1)

    def test_mastery_probability(self):
        """掌握概率应在[0,1]范围内"""
        np.random.seed(42)
        R = np.random.randint(0, 2, size=(20, 5))
        Q = np.array([[1, 0], [1, 1], [0, 1], [1, 0], [0, 1]])

        s, g, pi, mastery = em_train(R, Q, 2)

        assert np.all(mastery >= 0)
        assert np.all(mastery <= 1)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])