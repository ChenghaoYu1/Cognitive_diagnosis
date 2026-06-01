"""7
G-DINA 广义认知诊断模型
=======================
功能: 实现 G-DINA 的 EM 训练，为每个题目×属性模式独立估计成功概率。
      DINA 是 G-DINA 的特例（每个题目只有 2 种模式：全掌握/非全掌握）。

与 DINA 的核心差异:
  - DINA:      P(R=1 | α_c) = (1-s)^η · g^(1-η)，η ∈ {0,1}
  - G-DINA:    P(R=1 | α_c) = P_jt，t 是约简后的属性模式（2^(K*) 种可能）
  - 当 K* 较小时（通常 1-3），G-DINA 更灵活，不做 AND 假设

输出:
  outputs/gdina_mastery_prob.csv              （连续掌握概率）
  outputs/gdina_mastery_binary.csv            （二值掌握向量）
"""

import numpy as np
import pandas as pd
from pathlib import Path
import itertools

N_ATTRS = 6
MAX_ITER = 300
TOL = 1e-5
EPS = 1e-12
P_MIN = 0.01
P_MAX = 0.99


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def generate_all_patterns(K: int) -> np.ndarray:
    patterns = list(itertools.product([0, 1], repeat=K))
    return np.array(patterns, dtype=int)


def build_reduced_mapping(Q: np.ndarray, K: int) -> tuple:
    """为每题构建全模式→约简模式的映射

    对每道题 j，提取其要求的属性子集，将 2^K 个全模式映射到 2^(K*_j) 个约简模式。

    返回:
        maps  — list of (C,) arrays, maps[C] = 约简模式索引
        sizes — list of ints, 每道题的约简模式数
    """
    C = 2 ** K
    full = generate_all_patterns(K)
    J = Q.shape[0]

    maps = []
    sizes = []
    for j in range(J):
        required = np.where(Q[j].astype(bool))[0]
        K_star = len(required)
        if K_star == 0:
            maps.append(np.zeros(C, dtype=int))
            sizes.append(1)
            continue
        bits = full[:, required]
        idx = bits @ (2 ** np.arange(K_star - 1, -1, -1))
        maps.append(idx.astype(int))
        sizes.append(2 ** K_star)
    return maps, sizes


def em_train_gdina(R: np.ndarray, Q: np.ndarray,
                   K: int) -> tuple:
    """G-DINA EM 算法训练

    返回:
        item_params — list of arrays，每道题的 P_jt 参数
        reduced_maps — 约简映射
        pi          — (C,) 先验概率
        mastery_prob — (N, K) 连续掌握概率
    """
    N, J = R.shape
    C = 2 ** K
    full_patterns = generate_all_patterns(K)
    reduced_maps, reduced_sizes = build_reduced_mapping(Q, K)

    rng = np.random.RandomState(42)
    item_params = []
    for j, s in enumerate(reduced_sizes):
        base = float(R[:, j].mean())
        noise = rng.uniform(-0.1, 0.1, s)
        item_params.append(np.clip(np.full(s, base) + noise, P_MIN, P_MAX))
    pi = np.full(C, 1.0 / C)

    log_lik_list = []

    for iteration in range(1, MAX_ITER + 1):
        P_item = np.zeros((J, C))
        for j in range(J):
            P_item[j] = item_params[j][reduced_maps[j]]
        P1 = np.clip(P_item.T, EPS, 1 - EPS)

        log_lik = R @ np.log(P1).T + (1 - R) @ np.log(1 - P1).T
        log_post = log_lik + np.log(pi[None, :])
        log_post -= log_post.max(axis=1, keepdims=True)
        post = np.exp(log_post)
        post /= post.sum(axis=1, keepdims=True)
        
        log_lik_mix = log_lik + np.log(pi[None, :])
        log_lik_mix -= log_lik_mix.max(axis=1, keepdims=True)
        lik_mix = np.exp(log_lik_mix)
        total_log_lik = float(np.log(lik_mix.sum(axis=1)).sum())
        log_lik_list.append(total_log_lik)

        # ---- M-step ----
        max_diff = 0.0
        for j in range(J):
            for t in range(reduced_sizes[j]):
                mask = reduced_maps[j] == t
                denom = post[:, mask].sum()
                numer = (post[:, mask] * R[:, j:j+1]).sum()
                new_val = numer / max(denom, 1e-8)
                new_val = np.clip(new_val, P_MIN, P_MAX)
                diff = abs(new_val - item_params[j][t])
                max_diff = max(max_diff, diff)
                item_params[j][t] = new_val

        pi_new = post.sum(axis=0) / N
        max_diff = max(max_diff, np.max(np.abs(pi_new - pi)))
        pi = pi_new

        if iteration % 40 == 0:
            print(f"  Epoch {iteration:4d}/{MAX_ITER}  diff={max_diff:.2e}")
        if max_diff < TOL:
            print(f"  Epoch {iteration:4d}/{MAX_ITER}  diff={max_diff:.2e}  [收敛]")
            break

    project_root = get_project_root()
    log_lik_df = pd.DataFrame({
        'iteration': range(1, len(log_lik_list) + 1),
        'log_likelihood': log_lik_list
    })
    log_lik_path = project_root / 'outputs' / 'gdina_loglik.csv'
    log_lik_df.to_csv(log_lik_path, index=False)
    print(f"  已保存对数似然曲线 → {log_lik_path}")

    mastery_prob = post @ full_patterns
    return item_params, reduced_maps, pi, mastery_prob


def compute_pred_prob(R: np.ndarray, item_params: list,
                      reduced_maps: list, post: np.ndarray,
                      K: int) -> np.ndarray:
    """计算边缘预测概率 P_pred(i,j) = sum_c post_ic × P(R_ij=1|α_c)

    用于 theta_recovery 和 pred_acc 评估。
    """
    N, J = R.shape
    C = 2 ** K
    P_item = np.zeros((J, C))
    for j in range(J):
        P_item[j] = item_params[j][reduced_maps[j]]
    return post @ P_item.T  # (N, J)


def main():
    project_root = get_project_root()
    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    true_path = project_root / 'data' / 'processed' / 'student_mastery_true.csv'
    out_prob = project_root / 'outputs' / 'gdina_mastery_prob.csv'
    out_bin = project_root / 'outputs' / 'gdina_mastery_binary.csv'

    print("正在加载数据...")
    resp_df = pd.read_csv(resp_path)
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids].values
    Q = np.load(q_path)
    true_df = pd.read_csv(true_path)
    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    true_mastery = true_df[attr_names].values
    K = Q.shape[1]
    N, J = R.shape
    print(f"  学生: {N}, 题目: {J}, 属性: {K}")

    print("\n正在训练 G-DINA 模型 (EM)...")
    item_params, reduced_maps, pi, mastery_prob = em_train_gdina(R, Q, K)
    print(f"  训练完成: {len(item_params)} 道题")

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

    C = 2 ** K
    full_patterns = generate_all_patterns(K)
    P_item = np.zeros((J, C))
    for j in range(J):
        P_item[j] = item_params[j][reduced_maps[j]]
    P1 = np.clip(P_item.T, EPS, 1 - EPS)
    log_lik = R @ np.log(P1).T + (1 - R) @ np.log(1 - P1).T
    log_post = log_lik + np.log(pi[None, :])
    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= post.sum(axis=1, keepdims=True)

    np.save(project_root / 'outputs' / 'gdina_item_params.npy', np.array(item_params, dtype=object), allow_pickle=True)
    np.save(project_root / 'outputs' / 'gdina_reduced_maps.npy', np.array(reduced_maps, dtype=object), allow_pickle=True)
    np.save(project_root / 'outputs' / 'gdina_post.npy', post)
    print(f"  已保存 G-DINA 参数文件用于评估")

    pred_prob = compute_pred_prob(R, item_params, reduced_maps, post, K)
    pred_R = (pred_prob >= 0.5).astype(int)
    pred_acc = float((pred_R == R).mean())
    print(f"\n  G-DINA 预测 ACC (原生公式): {pred_acc:.4f}")


if __name__ == '__main__':
    main()
