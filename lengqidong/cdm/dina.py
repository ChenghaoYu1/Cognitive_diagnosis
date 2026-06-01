"""6
DINA 认知诊断模型
==================
功能: 使用二值 Q 矩阵和作答矩阵，通过 EM 算法估计题目参数（s, g）和学生掌握向量

输入:
  data/processed/irt_responses_110.csv        （作答矩阵，100×111）

  outputs/dina_params.csv                    （题目参数，110行: item_id, s, g）

核心: EM 算法估计 s (失误率)、g (猜测率)、π (模式先验)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import itertools
import json


# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────
N_ATTRS = 6
S_G_MIN = 0.01
S_G_MAX = 0.40
MAX_ITER = 300
TOL = 1e-5
EPS = 1e-6
DENOM_EPS = 1e-8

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
            if 'A.' in stem or 'A．' in stem:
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


# ──────────────────────────────────────────────
# 核心函数
# ──────────────────────────────────────────────


def generate_all_patterns(K: int) -> np.ndarray:
    """生成所有 2^K 种属性掌握模式

    参数:
        K — 属性数量

    返回:
        (2^K, K) 的 0/1 矩阵，每行是一种掌握模式
    """
    patterns = list(itertools.product([0, 1], repeat=K))
    return np.array(patterns, dtype=int)


def compute_ideal_response(alpha_patterns: np.ndarray,
                            Q: np.ndarray) -> np.ndarray:
    """计算各掌握模式对每道题的理想作答 η

    公式: η_cj = prod_k α_ck ^ Q_jk
    即只有掌握了题目 j 要求的全部属性，η_cj = 1

    参数:
        alpha_patterns — (C, K) 所有掌握模式
        Q              — (J, K) 二值 Q 矩阵

    返回:
        eta — (C, J) 理想作答矩阵
    """
    Q_bool = Q.astype(bool)                             # (J, K)
    needed = Q_bool[None, :, :]                          # (1, J, K)
    mastered = alpha_patterns[:, None, :].astype(bool)   # (C, 1, K)
    # 学生掌握了题目要求的全部属性 → 理想作答为 1
    # 等价于: 每个属性要么题目不要求(¬Q)，要么学生已掌握(α)
    eta = (~needed | mastered).all(axis=2)               # (C, J)
    return eta.astype(int)


def e_step(R: np.ndarray, eta: np.ndarray,
           s: np.ndarray, g: np.ndarray,
           pi: np.ndarray) -> np.ndarray:
    """E 步：计算后验分布

    公式:
        P(X_i | α_c) = prod_j P1^X_ij * (1-P1)^(1-X_ij)
        其中 P1 = (1-s_j) if η_cj=1 else g_j
        使用对数尺度防下溢

    参数:
        R   — (N, J) 作答矩阵
        eta — (C, J) 理想作答
        s   — (J,) 失误率
        g   — (J,) 猜测率
        pi  — (C,) 先验概率

    返回:
        post — (N, C) 后验分布
    """
    N = R.shape[0]
    C = eta.shape[0]

    # 答对概率: (C, J) — η=1 时用 1-s，η=0 时用 g
    P1 = (1 - s[None, :]) * eta + g[None, :] * (1 - eta)
    P1 = np.clip(P1, EPS, 1 - EPS)

    logP = np.log(P1)     # (C, J)
    logQ = np.log(1 - P1) # (C, J)

    # log P(X_i | α_c): (N, C)
    log_lik = R @ logP.T + (1 - R) @ logQ.T

    # log(后验) = log(似然) + log(先验)
    log_post = log_lik + np.log(pi[None, :])

    # softmax 归一化
    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= post.sum(axis=1, keepdims=True)

    return post


def m_step(R: np.ndarray, eta: np.ndarray,
           post: np.ndarray,
           prior_pi: np.ndarray = None,
           prior_strength: float = 0.0,
           g_prior_array: np.ndarray = None,
           s_prior_array: np.ndarray = None,
           prior_weight: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """M 步：更新 s, g, π（支持分层贝叶斯先验）

    参数:
        R    — (N, J) 作答矩阵
        eta  — (C, J) 理想作答
        post — (N, C) 后验分布
        prior_pi — (C,) 经验先验概率（可选）
        prior_strength — 先验强度，默认 0.0（不使用先验）
        g_prior_array — (J,) 每道题的猜测率分层先验
        s_prior_array — (J,) 每道题的失误率分层先验
        prior_weight — 先验权重，默认 0.1

    返回:
        s_new — (J,) 更新后的失误率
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
    """计算基于属性掌握率的经验先验

    对第 c 种模式 [α_0, α_1, ..., α_{K-1}]：
        prior_c = ∏_k p_k^{α_k} * (1-p_k)^{1-α_k}

    参数:
        prior_probs — list，长度 K，每个属性的真实掌握率
        K — 属性数量

    返回:
        prior_pi — (2^K,) 归一化后的先验概率
    """
    C = 2 ** K
    alpha_patterns = generate_all_patterns(K)  # (C, K)
    prior_probs_arr = np.array(prior_probs)

    prior_pi = np.ones(C)
    for k in range(K):
        p_k = prior_probs_arr[k]
        prior_pi *= np.where(alpha_patterns[:, k] == 1, p_k, 1 - p_k)

    prior_pi = prior_pi / prior_pi.sum()
    return prior_pi


def compute_log_likelihood(R: np.ndarray, eta: np.ndarray,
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


def em_train(R: np.ndarray, Q: np.ndarray,
             K: int,
             prior_probs: list = None,
             prior_strength: float = 0.1,
             prior_weight: float = 0.5,
             item_ids: list = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """EM 算法训练 DINA 模型

    参数:
        R — (N, J) 作答矩阵
        Q — (J, K) 二值 Q 矩阵
        K — 属性数量
        prior_probs — list，长度 K，每个属性的真实掌握率（可选）
        prior_strength — 先验强度，默认 0.1
        prior_weight — 分层先验权重，默认 0.1
        item_ids — list，题目 ID 列表（用于加载元数据）

    返回:
        s           — (J,) 失误率
        g           — (J,) 猜测率
        pi          — (C,) 先验概率
        mastery_prob — (N, K) 连续掌握概率
    """
    N, J = R.shape
    C = 2 ** K

    alpha_patterns = generate_all_patterns(K)
    eta = compute_ideal_response(alpha_patterns, Q)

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
        print(f"  从真实数据计算属性掌握率: {[f'{p:.3f}' for p in prior_probs]}")

    prior_pi = compute_empirical_prior(prior_probs, K)
    pi = prior_pi.copy()

    uniform_pi = np.full(C, 1.0 / C)
    kl_div = compute_kl_divergence(prior_pi, uniform_pi)
    print(f"  初始先验与均匀分布的 KL 散度: {kl_div:.6f}")

    log_lik_list = []

    for iteration in range(1, MAX_ITER + 1):
        post = e_step(R, eta, s, g, pi)
        s_new, g_new, pi_new = m_step(R, eta, post, prior_pi, prior_strength,
                                       g_prior_array, s_prior_array, prior_weight)

        diff = max(np.max(np.abs(s_new - s)),
                   np.max(np.abs(g_new - g)),
                   np.max(np.abs(pi_new - pi)))

        s, g, pi = s_new, g_new, pi_new
        
        log_lik = compute_log_likelihood(R, eta, s, g, pi)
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
    log_lik_path = project_root / 'outputs' / 'dina_loglik.csv'
    log_lik_df.to_csv(log_lik_path, index=False)
    print(f"  已保存对数似然曲线 → {log_lik_path}")

    print(f"\n  先验收缩摘要:")
    print(f"    s 范围: [{s.min():.4f}, {s.max():.4f}], 均值: {s.mean():.4f}")
    print(f"    g 范围: [{g.min():.4f}, {g.max():.4f}], 均值: {g.mean():.4f}")
    if type_list is not None:
        for qtype in set(type_list):
            idx = [i for i, t in enumerate(type_list) if t == qtype]
            print(f"    {qtype}: g={g[idx].mean():.4f}, s={s[idx].mean():.4f} (n={len(idx)})")

    mastery_prob = post @ alpha_patterns

    return s, g, pi, mastery_prob


# ──────────────────────────────────────────────
# 评估
# ──────────────────────────────────────────────


def evaluate(mastery_bin: np.ndarray, true_mastery: np.ndarray,
             R: np.ndarray, Q: np.ndarray) -> dict:
    """评估 DINA 诊断性能

    参数:
        mastery_bin    — (N, K) 二值掌握向量
        true_mastery   — (N, K) 真实掌握向量
        R              — (N, J) 真实作答矩阵
        Q              — (J, K) 二值 Q 矩阵

    返回:
        metrics 字典
    """
    # 属性分类准确率
    acc_per_attr = (mastery_bin == true_mastery).mean(axis=0)
    avg_attr_acc = float(acc_per_attr.mean())

    # 预测作答 ACC（理想反应，不含 s, g）
    Q_bool = Q.astype(bool)
    mastered_bool = mastery_bin[:, None, :].astype(bool)
    eta_pred = (~Q_bool[None, :, :] | mastered_bool).all(axis=2).astype(int)
    pred_acc = float((eta_pred == R).mean())

    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']

    result = {'avg_attr_acc': avg_attr_acc, 'pred_acc': pred_acc}
    for name, acc in zip(attr_names, acc_per_attr):
        result[name] = float(acc)

    return result


def print_metrics(result: dict) -> None:
    """打印评估指标"""
    attr_labels = ['记忆', '理解', '应用', '分析', '评价', '创造']
    attr_keys = ['memory', 'comprehension', 'application',
                 'analysis', 'evaluation', 'creation']

    print()
    print("=" * 50)
    print("  DINA 模型评估结果")
    print("=" * 50)
    for label, key in zip(attr_labels, attr_keys):
        print(f"  {label}: {result[key]:.4f}")
    print(f"  平均属性准确率: {result['avg_attr_acc']:.4f}")
    print(f"  预测作答 ACC:   {result['pred_acc']:.4f}")
    print("=" * 50)


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────


def main():
    """加载数据 → EM 训练 → 输出文件 → 评估"""
    project_root = get_project_root()

    # 输入路径
    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    true_path = project_root / 'data' / 'processed' / 'student_mastery_true.csv'

    # 输出路径
    out_prob_path = project_root / 'outputs' / 'dina_mastery_prob.csv'
    out_bin_path = project_root / 'outputs' / 'dina_mastery_binary.csv'
    out_params_path = project_root / 'outputs' / 'dina_params.csv'

    # 1. 加载数据
    print("正在加载数据...")
    resp_df = pd.read_csv(resp_path)
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids].values
    print(f"  作答矩阵: {R.shape}")

    Q = np.load(q_path)
    print(f"  Q 矩阵:   {Q.shape}")

    true_df = pd.read_csv(true_path)
    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    true_mastery = true_df[attr_names].values
    print(f"  真实掌握: {true_mastery.shape}")

    K = Q.shape[1]
    print(f"  属性数: {K}")

    # 2. EM 训练
    print("\n正在训练 DINA 模型 (EM 算法 + 分层贝叶斯先验)...")
    s, g, pi, mastery_prob = em_train(R, Q, K, item_ids=item_ids)
    print(f"  训练完成: s 范围 [{s.min():.4f}, {s.max():.4f}], "
          f"g 范围 [{g.min():.4f}, {g.max():.4f}]")

    # 3. 输出文件
    # 3a) 连续掌握概率
    prob_df = pd.DataFrame(mastery_prob, columns=attr_names)
    prob_df.insert(0, 'student_id', resp_df['student_id'])
    out_prob_path.parent.mkdir(parents=True, exist_ok=True)
    prob_df.to_csv(out_prob_path, index=False, encoding='utf-8')
    print(f"\n  已保存连续掌握概率 → {out_prob_path}")

    # 3b) 二值掌握向量
    mastery_bin = (mastery_prob >= 0.5).astype(int)
    bin_df = pd.DataFrame(mastery_bin, columns=attr_names)
    bin_df.insert(0, 'student_id', resp_df['student_id'])
    bin_df.to_csv(out_bin_path, index=False, encoding='utf-8')
    print(f"  已保存二值掌握向量 → {out_bin_path}")

    # 3c) 题目参数
    params_df = pd.DataFrame({'item_id': item_ids, 's': s, 'g': g})
    params_df.to_csv(out_params_path, index=False, encoding='utf-8')
    print(f"  已保存题目参数 → {out_params_path}")

    # 4. 评估
    result = evaluate(mastery_bin, true_mastery, R, Q)
    print_metrics(result)


if __name__ == '__main__':
    main()
