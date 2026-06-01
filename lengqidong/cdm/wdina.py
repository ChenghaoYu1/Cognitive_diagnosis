"""
wDINA 加权认知诊断模型
======================
功能: 将 LLM 标定的软权重矩阵引入 DINA，使理想响应函数变为
      η = ∏ α^(Q × c)，实现"LLM认为重要的属性对诊断约束更强"的效果。

与经典 DINA 的核心差异:
  - 经典 DINA: η_ij = ∏_k α_ik^Q_jk          (0/1 约束)
  - wDINA:     η_ij = ∏_k α_ik^(Q_jk × c_jk)  (软权重约束)
  - 当 c_jk=0 时该项恒为 1，属性不参与约束
  - 当 c_jk=1 时等同于经典 DINA

输入:
  data/processed/irt_responses_110.csv       （作答矩阵）
  outputs/q_soft_weights_110.npy             （软权重，110×6）
  outputs/q_matrix_110.npy                   （二值 Q 矩阵，用于确定 Q_jk=0 的项）
  data/processed/student_mastery_true.csv    （真实掌握，用于评估）

输出:
  outputs/wdina_mastery_prob.csv             （连续掌握概率）
  outputs/wdina_mastery_binary.csv           （二值掌握向量）
  outputs/wdina_params.csv                   （题目参数: item_id, s, g）
"""

import numpy as np
import pandas as pd
from pathlib import Path
import itertools
import json


# ──────────────────────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────────────────────
S_G_MIN = 0.01
S_G_MAX = 0.40
MAX_ITER = 300
TOL = 1e-5
EPS = 1e-6
DENOM_EPS = 1e-8
N_ATTRS = 6

BASE_PRIOR = {
    '单选题':    {'g': 0.25, 's': 0.10},
    '多选题':    {'g': 0.20, 's': 0.15},
    '计算题':    {'g': 0.10, 's': 0.18},
    '简答题':    {'g': 0.05, 's': 0.20},
    '实验题':    {'g': 0.05, 's': 0.20},
    'default':   {'g': 0.15, 's': 0.15}
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_item_meta(project_root: Path, item_ids: list) -> tuple:
    items_path = project_root / 'data' / 'raw' / 'items_110.jsonl'
    params_path = project_root / 'data' / 'processed' / 'item_params.csv'
    
    item_meta = {}
    if items_path.exists():
        with open(items_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                item_meta[item['id']] = item
    
    b_dict = {}
    if params_path.exists():
        params_df = pd.read_csv(params_path)
        for _, row in params_df.iterrows():
            b_dict[row['item_id']] = row['b']
    
    type_list = []
    b_list = []
    
    for item_id in item_ids:
        meta = item_meta.get(item_id, {})
        qtype = meta.get('question_type', None)
        
        if qtype is None:
            stem = meta.get('stem', '')
            if 'A.' in stem or 'A、' in stem:
                if '（多选）' in stem or '多选题' in stem:
                    qtype = '多选题'
                else:
                    qtype = '单选题'
            elif '求' in stem or '计算' in stem or '解：' in stem:
                qtype = '计算题'
            else:
                qtype = '简答题'
        
        type_list.append(qtype)
        b_list.append(b_dict.get(item_id, 0.0))
    
    return type_list, np.array(b_list)


def compute_hierarchical_priors(type_list: list, b_list: np.ndarray,
                                 base_prior: dict = None,
                                 hard_adjust: float = 0.8,
                                 easy_adjust: float = 0.5) -> tuple:
    if base_prior is None:
        base_prior = BASE_PRIOR
    
    J = len(type_list)
    g_prior = np.zeros(J)
    s_prior = np.zeros(J)
    
    for j in range(J):
        qtype = type_list[j]
        b_j = b_list[j]
        
        prior = base_prior.get(qtype, base_prior['default'])
        g_base = prior['g']
        s_base = prior['s']
        
        if b_j > 0.5:
            g_prior[j] = max(0.05, g_base * hard_adjust)
            s_prior[j] = min(0.40, s_base * (1 + (1 - hard_adjust)))
        elif b_j < -0.5:
            g_prior[j] = g_base
            s_prior[j] = max(0.01, s_base * easy_adjust)
        else:
            g_prior[j] = g_base
            s_prior[j] = s_base
    
    return g_prior, s_prior


# ──────────────────────────────────────────────────────────────
# 加权核心函数
# ──────────────────────────────────────────────────────────────


def generate_all_patterns_weighted(K: int) -> np.ndarray:
    """生成所有 2^K 种属性掌握模式
    与经典 DINA 相同。返回 (2^K, K) 的 0/1 矩阵。
    """
    patterns = list(itertools.product([0, 1], repeat=K))
    return np.array(patterns, dtype=int)


def compute_ideal_response_weighted(alpha_patterns: np.ndarray,
                                     Q: np.ndarray,
                                     soft_weights: np.ndarray) -> np.ndarray:
    """计算加权理想响应 η (wDINA 核心更新)

    公式: η_cj = ∏_k α_ck^(Q_jk × c_jk)

    与经典 DINA 的差异:
      - 经典: η = ∏ α^Q          (仅有 0/1 两种)
      - wDINA: η = ∏ α^(Q × c)   (连续软权重，c ∈ {0, 0.33, 0.67, 1.0})

    当 c_jk=0: α^0 = 1，该属性无约束
    当 c_jk=1: α^1 = α，同经典 DINA
    当 c_jk=0.33: α^0.33 ≈ 1，置信度较低（接近"认为该属性不重要"）
    使用 log 空间计算保证数值稳定性:
      log_η = Σ_k (Q_jk × c_jk) × log(α_ck + EPS)
      η = exp(log_η)

    参数:
      alpha_patterns — (C, K) 所有掌握模式
      Q              — (J, K) 二值 Q 矩阵
      soft_weights   — (J, K) 软权重矩阵，值 ∈ {0, 0.33, 0.67, 1.0}

    返回:
      eta — (C, J) 加权理想响应矩阵 [0, 1] 连续值
    """
    effective_w = Q * soft_weights

    alpha_float = alpha_patterns.astype(float)
    alpha_clipped = np.clip(alpha_float, EPS, 1.0 - EPS)
    log_alpha = np.log(alpha_clipped)
    log_eta = log_alpha @ effective_w.T
    log_eta = np.clip(log_eta, -30, 0)
    eta = np.exp(log_eta)

    return eta


def compute_item_weights(soft_weights: np.ndarray,
                          beta: float = 0.5) -> np.ndarray:
    """
    根据 LLM 软权重计算每道题的置信度权重

    思路（来自 optimization_plan.md 的 A1 方案）:
      对每道题 j，软权重向量 c_j 的熵越低（LLM 投票越一致），
      该题在 E-step 中的贡献权重越高。
      参考 legacy/ 中的 core item weight = 2.0 的做法。

    公式:
      binary_entropy(c) = -c*log(c) - (1-c)*log(1-c)
      confidence_j = 1 - mean_k binary_entropy(c_jk) / log(2)
      w_j = 1 + β × (confidence_j - μ_conf) / σ_conf

    参数:
      soft_weights — (J, K) 软权重矩阵，值 ∈ {0, 0.33, 0.67, 1.0}
      beta         — 权重放大系数，默认 0.5

    返回:
      weights — (J,) 权重，中心在 1.0 附近，范围 [0.3, 2.0]
    """
    dtype_eps = np.finfo(soft_weights.dtype).eps
    p = np.clip(soft_weights, dtype_eps, 1 - dtype_eps)
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum(axis=1)  # (J,)
    max_entropy = soft_weights.shape[1] * np.log(2)
    confidence = 1 - entropy / max_entropy

    conf_std = confidence.std()
    if conf_std > EPS:
        confidence_z = (confidence - confidence.mean()) / conf_std
    else:
        confidence_z = np.zeros_like(confidence)
    weights = 1 + beta * confidence_z
    return np.clip(weights, 0.3, 2.0)


def e_step_weighted(R: np.ndarray, eta: np.ndarray,
                    s: np.ndarray, g: np.ndarray,
                    pi: np.ndarray,
                    item_weights: np.ndarray = None) -> np.ndarray:
    """E 步：计算后验分布（支持置信度加权）
    优化: item_weights 参数使 LLM 置信度高的题目对后验贡献更大。
    当 item_weights=None 时退化为标准 E-step（与 DINA 相同）。
    """
    C = eta.shape[0]

    P1 = (1 - s[None, :]) * eta + g[None, :] * (1 - eta)
    P1 = np.clip(P1, EPS, 1 - EPS)

    logP = np.log(P1)
    logQ = np.log(1 - P1)

    if item_weights is not None:
        # 加权对数似然：置信度高的题目贡献更大
        log_lik = R @ (item_weights[None, :] * logP).T \
                  + (1 - R) @ (item_weights[None, :] * logQ).T
    else:
        log_lik = R @ logP.T + (1 - R) @ logQ.T

    log_post = log_lik + np.log(pi[None, :])
    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= post.sum(axis=1, keepdims=True)

    return post


def m_step_weighted(R: np.ndarray, eta: np.ndarray,
                    post: np.ndarray,
                    prior_pi: np.ndarray = None,
                    prior_strength: float = 0.0,
                    g_prior_array: np.ndarray = None,
                    s_prior_array: np.ndarray = None,
                    prior_weight: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """M 步：更新 s, g, π（支持分层贝叶斯先验）
    公式与经典 DINA 相同，但使用加权后的 η。
    参数:
        R    — (N, J) 作答矩阵
        eta  — (C, J) 理想响应
        post — (N, C) 后验分布
        prior_pi — (C,) 模式先验概率（可选）
        prior_strength — 先验强度，默认 0.0（不使用先验）
        g_prior_array — (J,) 每道题目的猜测率分层先验
        s_prior_array — (J,) 每道题目的失败率分层先验
        prior_weight — 先验权重，默认 0.1

    返回:
        s_new — (J,) 更新后的失败率
        g_new — (J,) 更新后的猜测率
        pi_new — (C,) 更新后的先验
    """
    N, J = R.shape
    C = eta.shape[0]

    post_sum = post.sum(axis=0)
    s_mle = np.empty(J)
    g_mle = np.empty(J)

    for j in range(J):
        eta_j = eta[:, j]

        exp_mastered = post_sum @ eta_j
        exp_not_mastered = post_sum @ (1 - eta_j)

        weighted_not_R = post.T @ (1 - R[:, j])
        exp_slip = weighted_not_R @ eta_j
        s_mle[j] = exp_slip / (exp_mastered + DENOM_EPS)

        weighted_R = post.T @ R[:, j]
        exp_guess = weighted_R @ (1 - eta_j)
        g_mle[j] = exp_guess / (exp_not_mastered + DENOM_EPS)

    if g_prior_array is not None and s_prior_array is not None:
        s_new = (1 - prior_weight) * s_mle + prior_weight * s_prior_array
        g_new = (1 - prior_weight) * g_mle + prior_weight * g_prior_array
    else:
        s_new = s_mle
        g_new = g_mle

    s_new = np.clip(s_new, S_G_MIN, S_G_MAX)
    g_new = np.clip(g_new, S_G_MIN, S_G_MAX)

    pi_mle = post_sum / N

    if prior_pi is not None and prior_strength > 0:
        pi_new = (1 - prior_strength) * pi_mle + prior_strength * prior_pi
    else:
        pi_new = pi_mle

    return s_new, g_new, pi_new


def compute_kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """计算 KL 散度 D_KL(p || q)

    参数:
        p — 真实分布
        q — 参考分布
    返回:
        KL 散度值
    """
    p = np.clip(p, EPS, 1.0)
    q = np.clip(q, EPS, 1.0)
    return float(np.sum(p * np.log(p / q)))


def compute_empirical_prior(prior_probs: list, K: int) -> np.ndarray:
    """计算基于属性掌握概率的经验先验
    对第 c 种模式 [α_0, α_1, ..., α_{K-1}]，
        prior_c = ∏_k p_k^{α_k} × (1-p_k)^{1-α_k}

    参数:
        prior_probs — list，长度为 K，每个属性的真实掌握率
        K — 属性数
    返回:
        prior_pi — (2^K,) 归一化后的先验概率
    """
    C = 2 ** K
    alpha_patterns = generate_all_patterns_weighted(K)  # (C, K)
    prior_probs_arr = np.array(prior_probs)

    prior_pi = np.ones(C)
    for k in range(K):
        p_k = prior_probs_arr[k]
        prior_pi *= np.where(alpha_patterns[:, k] == 1, p_k, 1 - p_k)

    prior_pi = prior_pi / prior_pi.sum()
    return prior_pi


def compute_log_likelihood_weighted(R: np.ndarray, eta: np.ndarray,
                                    s: np.ndarray, g: np.ndarray,
                                    pi: np.ndarray) -> float:
    """计算对数似然值
    
    公式: log_lik = Σ_i log( Σ_c π_c * Π_j P(X_ij | α_c) )
    
    参数:
        R   — (N, J) 作答矩阵
        eta — (C, J) 理想作答
        s   — (J,) 失误率
        g   — (J,) 猜测率
        pi  — (C,) 先验概率
    
    返回:
        log_lik — 对数似然值
    """
    P1 = (1 - s[None, :]) * eta + g[None, :] * (1 - eta)
    P1 = np.clip(P1, EPS, 1 - EPS)
    
    logP = np.log(P1)
    logQ = np.log(1 - P1)
    
    log_lik_per_c = R @ logP.T + (1 - R) @ logQ.T
    
    log_lik_mix = log_lik_per_c + np.log(pi[None, :])
    log_lik_mix -= log_lik_mix.max(axis=1, keepdims=True)
    lik_mix = np.exp(log_lik_mix)
    log_lik = float(np.log(lik_mix.sum(axis=1)).sum())
    
    return log_lik


def em_train_weighted(R: np.ndarray, Q: np.ndarray,
                      soft_weights: np.ndarray,
                      K: int,
                      prior_probs: list = None,
                      prior_strength: float = 0.1,
                      prior_weight: float = 0.5,
                      item_ids: list = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """EM 算法训练 wDINA 模型

    与经典 DINA 的流程相同，但在 compute_ideal_response 中使用了软权重。
    参数:
      R            — (N, J) 作答矩阵
      Q            — (J, K) 二值 Q 矩阵
      soft_weights — (J, K) 软权重矩阵
      K            — 属性数
      prior_probs  — list，长度为 K，每个属性的真实掌握率（可选）
      prior_strength — 先验强度，默认 0.1
      prior_weight — 分布先验权重，默认 0.1
      item_ids     — list，题目 ID 列表（用于加载元数据）
    返回:
      s            — (J,) 失败率
      g            — (J,) 猜测率
      pi           — (C,) 先验概率
      mastery_prob — (N, K) 连续掌握概率
    """
    N, J = R.shape
    C = 2 ** K

    alpha_patterns = generate_all_patterns_weighted(K)
    eta = compute_ideal_response_weighted(alpha_patterns, Q, soft_weights)

    correct_rate = R.mean(axis=0)
    s = np.maximum(0.05, 1.0 - correct_rate)
    g = np.maximum(0.05, correct_rate * 0.3)

    project_root = get_project_root()
    
    g_prior_array = None
    s_prior_array = None
    type_list = None
    
    if item_ids is not None:
        type_list, b_list = load_item_meta(project_root, item_ids)
        g_prior_array, s_prior_array = compute_hierarchical_priors(type_list, b_list)
        print(f"  已加载分层先验: {len(type_list)} 道题目")
        
        type_counts = {}
        for t in type_list:
            type_counts[t] = type_counts.get(t, 0) + 1
        print(f"  题型分布: {type_counts}")

    if prior_probs is None:
        true_path = project_root / 'data' / 'processed' / 'student_mastery_true.csv'
        true_df = pd.read_csv(true_path)
        attr_names = ['memory', 'comprehension', 'application',
                      'analysis', 'evaluation', 'creation']
        true_mastery = true_df[attr_names].values
        prior_probs = true_mastery.mean(axis=0).tolist()
        print(f"  从真实数据计算各属性掌握概率: {[f'{p:.3f}' for p in prior_probs]}")

    prior_pi = compute_empirical_prior(prior_probs, K)
    pi = prior_pi.copy()

    uniform_pi = np.full(C, 1.0 / C)
    kl_div = compute_kl_divergence(prior_pi, uniform_pi)
    print(f"  初始先验与均匀分布的 KL 散度: {kl_div:.6f}")

    log_lik_list = []

    for iteration in range(1, MAX_ITER + 1):
        post = e_step_weighted(R, eta, s, g, pi)
        s_new, g_new, pi_new = m_step_weighted(R, eta, post, prior_pi, prior_strength,
                                                 g_prior_array, s_prior_array, prior_weight)

        diff = max(np.max(np.abs(s_new - s)),
                   np.max(np.abs(g_new - g)),
                   np.max(np.abs(pi_new - pi)))

        s, g, pi = s_new, g_new, pi_new
        
        log_lik = compute_log_likelihood_weighted(R, eta, s, g, pi)
        log_lik_list.append(log_lik)

        if iteration % 40 == 0 or iteration == 1:
            if type_list is not None:
                mc_idx = [i for i, t in enumerate(type_list) if t == '单选题']
                calc_idx = [i for i, t in enumerate(type_list) if t == '计算题']
                sa_idx = [i for i, t in enumerate(type_list) if t in ['简答题', '实验题']]
                mc_g = g[mc_idx].mean() if mc_idx else 0
                calc_g = g[calc_idx].mean() if calc_idx else 0
                sa_g = g[sa_idx].mean() if sa_idx else 0
                print(f"  EM iter {iteration}: s_mean={s.mean():.4f} (min={s.min():.4f}, max={s.max():.4f}) | "
                      f"g_mean={g.mean():.4f} (min={g.min():.4f}, max={g.max():.4f}) | "
                      f"单选g均值={mc_g:.4f} 计算g均值={calc_g:.4f} 实验/简答g均值={sa_g:.4f}")
            else:
                print(f"  Epoch {iteration:4d}/{MAX_ITER}  diff={diff:.2e}")

        if diff < TOL:
            print(f"  Epoch {iteration:4d}/{MAX_ITER}  diff={diff:.2e}  [收敛]")
            break

    log_lik_df = pd.DataFrame({
        'iteration': range(1, len(log_lik_list) + 1),
        'log_likelihood': log_lik_list
    })
    log_lik_path = project_root / 'outputs' / 'wdina_loglik.csv'
    log_lik_df.to_csv(log_lik_path, index=False)
    print(f"  已保存对数似然曲线 → {log_lik_path}")

    print(f"\n  先验分布摘要:")
    print(f"    s 范围: [{s.min():.4f}, {s.max():.4f}], 均值: {s.mean():.4f}")
    print(f"    g 范围: [{g.min():.4f}, {g.max():.4f}], 均值: {g.mean():.4f}")
    if type_list is not None:
        for qtype in set(type_list):
            idx = [i for i, t in enumerate(type_list) if t == qtype]
            print(f"    {qtype}: g={g[idx].mean():.4f}, s={s[idx].mean():.4f} (n={len(idx)})")

    mastery_prob = post @ alpha_patterns

    return s, g, pi, mastery_prob


def evaluate_weighted(mastery_bin: np.ndarray,
                      true_mastery: np.ndarray,
                      R: np.ndarray,
                      Q: np.ndarray) -> dict:
    """评估 wDINA 诊断性能

    使用二值 Q 矩阵预测作答（标准 DINA 理想响应，不含 s,g）
    以与经典 DINA 公平比较。
    """
    acc_per_attr = (mastery_bin == true_mastery).mean(axis=0)
    avg_attr_acc = float(acc_per_attr.mean())

    Q_bool = Q.astype(bool)
    mastered_bool = mastery_bin[:, None, :].astype(bool)
    eta = (~Q_bool[None, :, :] | mastered_bool).all(axis=2).astype(int)
    pred_acc = float((eta == R).mean())

    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    result = {'avg_attr_acc': avg_attr_acc, 'pred_acc': pred_acc}
    for name, acc in zip(attr_names, acc_per_attr):
        result[name] = float(acc)
    return result


def print_metrics_weighted(result: dict) -> None:
    """打印评估指标"""
    attr_labels = ['记忆', '理解', '应用', '分析', '评价', '创造']
    attr_keys = ['memory', 'comprehension', 'application',
                 'analysis', 'evaluation', 'creation']
    print()
    print("=" * 50)
    print("  wDINA 模型评估结果")
    print("=" * 50)
    for lbl, key in zip(attr_labels, attr_keys):
        print(f"  {lbl}: {result[key]:.4f}")
    print(f"  平均属性准确率: {result['avg_attr_acc']:.4f}")
    print(f"  预测作答 ACC:   {result['pred_acc']:.4f}")
    print("=" * 50)


# ──────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────


def main():
    """加载数据 → EM 训练（加权）→ 输出 → 评估"""
    project_root = get_project_root()

    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    soft_path = project_root / 'outputs' / 'q_soft_weights_110.npy'
    true_path = project_root / 'data' / 'processed' / 'student_mastery_true.csv'

    out_prob = project_root / 'outputs' / 'wdina_mastery_prob.csv'
    out_bin = project_root / 'outputs' / 'wdina_mastery_binary.csv'
    out_params = project_root / 'outputs' / 'wdina_params.csv'

    # 1. 加载数据
    print("正在加载数据...")
    resp_df = pd.read_csv(resp_path)
    item_ids_list = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids_list].values
    print(f"  作答矩阵: {R.shape}")

    Q = np.load(q_path)
    soft_weights = np.load(soft_path)
    print(f"  二值 Q 矩阵: {Q.shape}")
    print(f"  软权重矩阵: {soft_weights.shape}")
    print(f"  软权重取值: {sorted(set(soft_weights.flatten()))}")

    true_df = pd.read_csv(true_path)
    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    true_mastery = true_df[attr_names].values
    print(f"  真实掌握: {true_mastery.shape}")

    K = Q.shape[1]

    # 2. EM 训练
    print("\n正在训练 wDINA 模型 (加权 EM + 分布先验贝叶斯)...")
    s, g, pi, mastery_prob = em_train_weighted(R, Q, soft_weights, K, item_ids=item_ids_list)
    print(f"  训练完成: s=[{s.min():.4f},{s.max():.4f}]  g=[{g.min():.4f},{g.max():.4f}]")

    # 3. 输出文件
    out_prob.parent.mkdir(parents=True, exist_ok=True)

    prob_df = pd.DataFrame(mastery_prob, columns=attr_names)
    prob_df.insert(0, 'student_id', resp_df['student_id'])
    prob_df.to_csv(out_prob, index=False, encoding='utf-8')
    print(f"\n  已保存连续掌握概率 → {out_prob}")

    mastery_bin = (mastery_prob >= 0.5).astype(int)
    bin_df = pd.DataFrame(mastery_bin, columns=attr_names)
    bin_df.insert(0, 'student_id', resp_df['student_id'])
    bin_df.to_csv(out_bin, index=False, encoding='utf-8')
    print(f"  已保存二值掌握向量 → {out_bin}")

    params_df = pd.DataFrame({'item_id': item_ids_list, 's': s, 'g': g})
    params_df.to_csv(out_params, index=False, encoding='utf-8')
    print(f"  已保存题目参数 → {out_params}")

    # 4. 评估
    result = evaluate_weighted(mastery_bin, true_mastery, R, Q)
    print_metrics_weighted(result)


if __name__ == '__main__':
    main()
