"""
冷启动实验脚本
================

实验 A: 新题冷启动
  - 仅依赖作答数据，用 LLM 软权重预测新题

实验 B: 新生冷启动
  - 少量作答掌握向逐步恢复，随题量变化
  - 优化说明（参考 legacy/ 的 Bayesian EAP 思路）：
    - NeuralCDM/Conf-NeuralCDM 不再用 SGD 优化 embedding，
      改为与 DINA 同样的离散属性模式后验估计（2^K 种模式 × 贝叶斯后验），
      使所有模型在相同推理框架下公平比较。
    - G-DINA 使用简约模式映射，独立估计每题的成功概率。
    - 每题量做 5 次随机抽题取平均，降低单次抽样波动。

输出:
  outputs/cold_start_new_items.csv        — 新题预测结果
  outputs/cold_start_new_students.csv     — 新生诊断结果
  outputs/figures/cold_start_recovery.png — 新生恢复折线图（含误差带）
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ------------------------------------------------------------
# 路径与全局常量
# ------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cdm.dina import generate_all_patterns
from cdm.neural_cdm import NeuralCDMv2
from cdm.conf_neural_cdm import ConfNeuralCDM
from cdm.gdina import em_train_gdina, build_reduced_mapping

DEVICE = torch.device('cpu')
RANDOM_SEED = 42
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
N_ITEMS = 110
N_STUDENTS = 100
N_ATTRS = 6
N_NEW_ITEMS = 5
N_HELD_OUT = 10
N_REPLICATES = 5
EPS = 1e-6

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ------------------------------------------------------------
# 数据加载
# ------------------------------------------------------------


def load_responses() -> tuple:
    """加载作答矩阵 (N, J) 和 item_id 列表"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in df.columns if c != 'student_id']
    R = df[item_ids].values
    return R, item_ids


def load_true_mastery() -> np.ndarray:
    """加载真实掌握向量 (N, K)"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv')
    return df[ATTR_NAMES].values


# ------------------------------------------------------------
# 训练辅助函数
# ------------------------------------------------------------


def train_test_split_manual(arr, test_size, seed):
    """手动训练/验证集划分"""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(arr))
    split = int(len(arr) * (1 - test_size))
    return arr[perm[:split]], arr[perm[split:]]


def make_triples(R, indices, J):
    """将 (N, J) 作答矩阵展平为 (s_ids, i_ids, responses) 三元组"""
    s = np.repeat(indices, J)
    i = np.tile(np.arange(J), len(indices))
    r = R[indices].ravel().astype(np.float32)
    return s, i, r


def train_neural_model(model_class, R, Q_input, N, J, K,
                       lr=0.01, epochs=100, batch_size=32,
                       is_conf=False):
    """
    训练 NeuralCDM / Conf-NeuralCDM 模型
    返回训练好的模型（最佳验证 ACC 版本）
    """
    stu_ids = np.arange(N)
    train_idx, val_idx = train_test_split_manual(
        stu_ids, test_size=0.2, seed=RANDOM_SEED)

    tr_s, tr_i, tr_r = make_triples(R, train_idx, J)
    va_s, va_i, va_r = make_triples(R, val_idx, J)

    tr_s = torch.tensor(tr_s, device=DEVICE)
    tr_i = torch.tensor(tr_i, device=DEVICE)
    tr_r = torch.tensor(tr_r, device=DEVICE)
    va_s = torch.tensor(va_s, device=DEVICE)
    va_i = torch.tensor(va_i, device=DEVICE)
    va_r = torch.tensor(va_r, device=DEVICE)

    model = model_class(N, J, K).to(DEVICE)
    q_t = torch.tensor(Q_input, dtype=torch.float32, device=DEVICE)
    if is_conf:
        model.soft_matrix.data.copy_(q_t)
    else:
        model.q_matrix.data.copy_(q_t)

    if is_conf:
        optimizer = optim.Adam([
            {'params': model.student_emb.parameters(), 'lr': lr * 5},
            {'params': model.slip_emb.parameters(), 'lr': lr},
            {'params': model.guess_emb.parameters(), 'lr': lr},
        ], weight_decay=0.0)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    criterion = nn.BCELoss()
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_s), device=DEVICE)
        for start in range(0, len(tr_s), batch_size):
            idx = perm[start:start + batch_size]
            out = model(tr_s[idx], tr_i[idx])
            if is_conf:
                out = out[0]
            loss = criterion(out, tr_r[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for start in range(0, len(va_s), batch_size):
                end = start + batch_size
                out = model(va_s[start:end], va_i[start:end])
                if is_conf:
                    out = out[0]
                pred_bin = (out >= 0.5).float()
                correct += (pred_bin == va_r[start:end]).sum().item()
                total += len(va_r[start:end])
        val_acc = correct / total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()

    model.load_state_dict(best_state)
    return model


def extract_mastery_from_model(model) -> np.ndarray:
    """提取模型的连续掌握概率伪 (N, K)"""
    model.eval()
    with torch.no_grad():
        alpha = torch.sigmoid(model.student_emb.weight)
    return alpha.cpu().numpy()


def extract_slip_guess_from_model(model) -> tuple:
    """提取模型的 slip / guess 参数 (J,)"""
    model.eval()
    with torch.no_grad():
        slip = torch.sigmoid(model.slip_emb.weight).squeeze().cpu().numpy()
        guess = torch.sigmoid(model.guess_emb.weight).squeeze().cpu().numpy()
    return slip, guess


def estimate_pi_from_mastery(mastery_prob: np.ndarray) -> np.ndarray:
    """
    从训练集的掌握概率估计属性模式先验 π

    将连续掌握概率二值化后，统计 2^K 种模式的出现频率。
    """
    patterns = generate_all_patterns(mastery_prob.shape[1])
    mastery_bin = (mastery_prob >= 0.5).astype(int)
    C = patterns.shape[0]
    counts = np.zeros(C)
    for i in range(C):
        counts[i] = (mastery_bin == patterns[i]).all(axis=1).sum()
    pi = counts / counts.sum()
    pi = np.clip(pi, EPS, None)
    pi /= pi.sum()
    return pi


# ------------------------------------------------------------
# 统一的新生掌握向估计（离散属性模式后验）
# ------------------------------------------------------------
# 参考 legacy/ 中的 Bayesian EAP：
#   - 将能力空间离散化 → 计算每点的似然 → 乘以先验 → 后验 → EAP
# 此处将 2^K 种属性掌握模式作为离散空间，
# 对四个模型使用相同的贝叶斯后验框架，以 π 计算公式统一。
# ------------------------------------------------------------


def estimate_mastery_gdina(
    R_new, item_indices, item_params, reduced_maps, pi, K
) -> np.ndarray:
    """
    G-DINA 使用的新生掌握向估计（离散属性模式后验）

    参数:
        R_new        — (1, k) 新生作答
        item_indices — (k,) 题目索引
        item_params  — list of arrays，每道题的 P_jt 参数
        reduced_maps — 简约映射
        pi           — (C,) 模式先验
        K            — 属性数

    返回:
        mastery_prob — (K,) 连续掌握概率
    """
    patterns = generate_all_patterns(K)
    C = patterns.shape[0]

    P1 = np.zeros((C, len(item_indices)))
    for idx, j in enumerate(item_indices):
        P1[:, idx] = item_params[j][reduced_maps[j]]
    P1 = np.clip(P1, EPS, 1 - EPS)

    logP = np.log(P1)
    logQ = np.log(1 - P1)

    log_lik = R_new @ logP.T + (1 - R_new) @ logQ.T

    log_post = log_lik + np.log(pi[None, :] + EPS)
    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= post.sum(axis=1, keepdims=True)

    mastery_prob = post @ patterns
    return mastery_prob.squeeze()


def estimate_mastery_discrete_posterior(
    R_new, item_indices, W, s, g, pi, K, weighted=False
) -> np.ndarray:
    """
    离散属性模式贝叶斯后验 → 边缘掌握概率

    参数:
        R_new        — (1, k) 新生作答
        item_indices — (k,) 题目索引
        W            — (J, K) 权重矩阵：DINA/NNCDM 用 Q, wDINA 用 Q*Q_soft, Conf-NNCDM 用 Q_soft
        s, g         — (J,) slip / guess
        pi           — (C,) 模式先验
        K            — 属性数
        weighted     — True: 连续 π (wDINA/Conf-NNCDM), False: 阶跃 π (DINA/NNCDM)

    返回:
        mastery_prob — (K,) 连续掌握概率
    """
    patterns = generate_all_patterns(K)
    C = patterns.shape[0]
    W_sub = W[item_indices]
    s_sub = s[item_indices]
    g_sub = g[item_indices]

    if weighted:
        # 连续 π: π_cj = prod_k α_ck ^ W_jk
        log_alpha = np.log(patterns.astype(float) + EPS)
        log_eta = log_alpha @ W_sub.T
        eta = np.exp(log_eta)
    else:
        # 阶跃 π: π_cj = AND_k(α_ck ≧ W_jk)  其中 W ∈ {0,1}
        W_bool = W_sub.astype(bool)
        needed = W_bool[None, :, :]
        mastered = patterns[:, None, :].astype(bool)
        eta = (~needed | mastered).all(axis=2).astype(int)

    # P(response = 1 | pattern) = (1-s)*π + g*(1-π)
    P1 = (1 - s_sub[None, :]) * eta + g_sub[None, :] * (1 - eta)
    P1 = np.clip(P1, EPS, 1 - EPS)

    logP = np.log(P1)
    logQ = np.log(1 - P1)

    # log P(R | α_c) — 贝叶斯似然
    log_lik = R_new @ logP.T + (1 - R_new) @ logQ.T

    # log 后验 = log 似然 + log 先验
    log_post = log_lik + np.log(pi[None, :] + EPS)
    log_post -= log_post.max(axis=1, keepdims=True)
    post = np.exp(log_post)
    post /= post.sum(axis=1, keepdims=True)

    # 边缘掌握概率
    mastery_prob = post @ patterns
    return mastery_prob.squeeze()


# ============================================================
# 实验 A：新题冷启动
# ============================================================

def run_new_item_experiment() -> dict:
    """
    新题冷启动实验
    
    留出5题，仅用LLM软权重推断Q矩阵，
    用 wDINA 和 Conf-NeuralCDM 预测全班作答，
    对比随机猜测（ACC≈50%）
    """
    print("\n" + "=" * 55)
    print("  实验 A：新题冷启动")
    print("=" * 55)

    R, item_ids = load_responses()
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)

    N, J = R.shape
    K = Q_soft.shape[1]
    print(f"  学生: {N}, 题目数: {J}, 属性: {K}")

    rng = np.random.RandomState(RANDOM_SEED)
    all_indices = np.arange(J)
    rng.shuffle(all_indices)
    new_indices = all_indices[:N_NEW_ITEMS]
    train_indices = all_indices[N_NEW_ITEMS:]
    print(f"  训练题数: {len(train_indices)}, 新题数: {len(new_indices)}")
    print(f"  新题索引: {new_indices.tolist()}")

    R_train = R[:, train_indices]
    R_new = R[:, new_indices]
    Q_train = Q[train_indices]
    Q_soft_train = Q_soft[train_indices]
    Q_new = Q[new_indices]
    Q_soft_new = Q_soft[new_indices]
    J_train = len(train_indices)

    print("\n  训练 wDINA（训练题）...")
    from cdm.wdina import em_train_weighted
    s_wdina, g_wdina, pi_wdina, mastery_wdina = em_train_weighted(
        R_train, Q_train, Q_soft_train, K)
    
    print("\n  训练 Conf-NeuralCDM（训练题）...")
    conf_model = train_neural_model(
        ConfNeuralCDM, R_train, Q_soft_train,
        N, J_train, K,
        lr=0.01, epochs=100, is_conf=True)

    alpha_conf = extract_mastery_from_model(conf_model)
    print(f"  Conf-NeuralCDM α 范围: [{alpha_conf.min():.4f}, {alpha_conf.max():.4f}]")

    print("\n  预测新题作答...")
    
    # wDINA 预测
    W_new_wdina = Q_new * Q_soft_new
    log_alpha_wdina = np.log(np.clip(mastery_wdina, EPS, 1.0))
    log_eta_wdina = log_alpha_wdina @ W_new_wdina.T
    eta_wdina = np.exp(log_eta_wdina)
    P1_wdina = (1 - s_wdina[new_indices][None, :]) * eta_wdina + g_wdina[new_indices][None, :] * (1 - eta_wdina)
    y_pred_wdina = (P1_wdina >= 0.5).astype(int)
    
    # Conf-NeuralCDM 预测
    log_alpha_conf = np.log(np.clip(alpha_conf, EPS, 1.0))
    log_eta_conf = log_alpha_conf @ Q_soft_new.T
    eta_conf = np.exp(log_eta_conf)
    y_pred_conf = (eta_conf >= 0.5).astype(int)

    acc_wdina = float((y_pred_wdina == R_new).mean())
    acc_conf = float((y_pred_conf == R_new).mean())

    random_pred = rng.binomial(1, 0.5, size=R_new.shape)
    random_acc = float((random_pred == R_new).mean())

    print(f"\n  wDINA 预测 ACC:        {acc_wdina:.4f}")
    print(f"  Conf-NeuralCDM 预测 ACC: {acc_conf:.4f}")
    print(f"  随机猜测 ACC:          {random_acc:.4f}")
    print(f"  wDINA 提升:            {acc_wdina - random_acc:+.4f}")
    print(f"  Conf-NeuralCDM 提升:   {acc_conf - random_acc:+.4f}")

    return {
        'new_item_indices': new_indices.tolist(),
        'wdina_acc': acc_wdina,
        'conf_neuralcdm_acc': acc_conf,
        'random_baseline': random_acc,
        'predictions_wdina': y_pred_wdina,
        'predictions_conf': y_pred_conf,
        'true_responses': R_new,
    }


def plot_new_item_comparison(result: dict, save_path: Path) -> None:
    """绘制新题冷启动柱状图"""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    models = ['随机猜测', 'wDINA', 'Conf-NeuralCDM']
    accs = [result['random_baseline'], result['wdina_acc'], result['conf_neuralcdm_acc']]
    colors = ['#95a5a6', '#27ae60', '#f39c12']
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    x = np.arange(len(models))
    bars = ax.bar(x, accs, color=colors, width=0.6, edgecolor='black', linewidth=1.2)
    
    for bar, acc in zip(bars, accs):
        height = bar.get_height()
        ax.annotate(f'{acc:.4f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords='offset points',
                    ha='center', va='bottom',
                    fontsize=12, fontweight='bold')
    
    ax.set_ylabel('预测准确率 (ACC)', fontsize=12)
    ax.set_xlabel('模型', fontsize=12)
    ax.set_title('新题冷启动：作答预测准确率对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylim(0, 1.0)
    ax.axhline(y=0.5, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='随机基准 (50%)')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存柱状图 → {save_path}")


# ============================================================
# 实验 B：新生冷启动（优化版）
# ============================================================

def run_new_student_experiment() -> tuple:
    """
    新生冷启动实验（优化版）

    优化点:
      1. 四个模型均使用统一的离散属性模式后验估计（Bayesian EAP 思想）
      2. 每题量做 N_REPLICATES 次随机抽题取平均，降低抽样波动
      3. NeuralCDM/Conf-NeuralCDM 从训练数据中估计模式先验 π
      4. 记录标准差，绘图时添加误差带
    """
    print("\n" + "=" * 55)
    print("  实验 B：新生冷启动（优化版）")
    print("=" * 55)

    # 1. 加载数据
    R, item_ids = load_responses()
    true_mastery = load_true_mastery()
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)

    N, J = R.shape
    K = Q.shape[1]

    # 2. 留出 10 名学生
    rng = np.random.RandomState(RANDOM_SEED)
    all_stu = np.arange(N)
    rng.shuffle(all_stu)
    held_out = all_stu[:N_HELD_OUT]
    train_stu = all_stu[N_HELD_OUT:]
    N_train = len(train_stu)
    print(f"  训练学生: {N_train}, 留出学生: {len(held_out)}")

    R_train = R[train_stu]
    R_held = R[held_out]
    true_mastery_held = true_mastery[held_out]

    # 3. 训练四个模型
    # 3a) DINA — 用全部训练数据做 EM
    print("\n  训练 DINA ...")
    from cdm.dina import em_train
    s_dina, g_dina, pi_dina, mastery_dina = em_train(R_train, Q, K)
    # DINA 的 π 权自 EM 估计的模式先验，作为所有模型的共享先验
    pi_shared = pi_dina.copy()

    # 3b) wDINA — 加权 EM
    print("\n  训练 wDINA ...")
    from cdm.wdina import em_train_weighted
    s_wdina, g_wdina, pi_wdina, mastery_wdina = em_train_weighted(R_train, Q, Q_soft, K)

    # 3c) G-DINA — 广义 DINA
    print("\n  训练 G-DINA ...")
    gdina_item_params, gdina_reduced_maps, pi_gdina, mastery_gdina = em_train_gdina(R_train, Q, K)

    # 3d) NeuralCDM — SGD 训练
    print("\n  训练 NeuralCDM ...")
    neural_model = train_neural_model(
        NeuralCDMv2, R_train, Q,
        N_train, J, K,
        lr=0.002, epochs=200, is_conf=False)
    neural_slip, neural_guess = extract_slip_guess_from_model(neural_model)

    # 3e) Conf-NeuralCDM — SGD 训练
    print("\n  训练 Conf-NeuralCDM ...")
    conf_model = train_neural_model(
        ConfNeuralCDM, R_train, Q_soft,
        N_train, J, K,
        lr=0.01, epochs=100, is_conf=True)
    conf_slip, conf_guess = extract_slip_guess_from_model(conf_model)

    # 各模型的权重矩阵 W 与 weighted 标志
    #   DINA:           W = Q (binary),        weighted=False
    #   NeuralCDM:      W = Q (binary),        weighted=False
    #   wDINA:          W = Q * Q_soft,        weighted=True
    #   Conf-NeuralCDM: W = Q_soft,            weighted=True
    W_binary = Q.astype(np.float32)
    W_weighted_wdina = (Q * Q_soft).astype(np.float32)
    W_weighted_conf = Q_soft.astype(np.float32)

    models_info = {
        'DINA':           {'W': W_binary,           's': s_dina,       'g': g_dina,       'pi': pi_dina,       'weighted': False},
        'wDINA':          {'W': W_weighted_wdina,   's': s_wdina,      'g': g_wdina,      'pi': pi_wdina,      'weighted': True},
        'G-DINA':         {'item_params': gdina_item_params, 'reduced_maps': gdina_reduced_maps, 'pi': pi_gdina, 'is_gdina': True},
        'NeuralCDM':      {'W': W_binary,           's': neural_slip,  'g': neural_guess, 'pi': pi_shared,     'weighted': False},
        'Conf-NeuralCDM': {'W': W_weighted_conf,    's': conf_slip,    'g': conf_guess,   'pi': pi_shared,     'weighted': True},
    }

    # 4. 对每名新生，按不同题量多次随机抽样，估计掌握向量
    max_qty = J
    base_quantities = [5, 10, 20, 40, 70, 110]
    quantities = [q for q in base_quantities if q <= max_qty]

    # raw_all[model_name][qty] = list of (N_HELD_OUT * N_REPLICATES) acc values
    raw_all = {}
    for name in models_info:
        raw_all[name] = {q: [] for q in quantities}

    for held_idx in range(N_HELD_OUT):
        student_id = held_out[held_idx]
        responses = R_held[held_idx]
        true_alpha = true_mastery_held[held_idx]

        for rep in range(N_REPLICATES):
            # 每次 replicate 用不同种子，保证抽样独立
            rng_rep = np.random.RandomState(RANDOM_SEED + student_id * 100 + rep)
            item_order = np.arange(J)
            rng_rep.shuffle(item_order)

            for qty in quantities:
                items = item_order[:qty]
                R_sub = responses[items].reshape(1, -1)

                for name, info in models_info.items():
                    if info.get('is_gdina'):
                        alpha_est = estimate_mastery_gdina(
                            R_sub, items,
                            item_params=info['item_params'],
                            reduced_maps=info['reduced_maps'],
                            pi=info['pi'],
                            K=K,
                        )
                    else:
                        alpha_est = estimate_mastery_discrete_posterior(
                            R_sub, items,
                            W=info['W'],
                            s=info['s'],
                            g=info['g'],
                            pi=info['pi'],
                            K=K,
                            weighted=info['weighted'],
                        )
                    acc = (np.round(alpha_est) == true_alpha).mean()
                    raw_all[name][qty].append(acc)

        if (held_idx + 1) % 2 == 0:
            print(f"  已处理 {held_idx + 1}/{N_HELD_OUT} 名新生")

    # 5. 汇总：均值 ± 标准差
    avg_results = {}
    std_results = {}
    for name in models_info:
        avg_results[name] = {}
        std_results[name] = {}
        for qty in quantities:
            vals = raw_all[name][qty]
            avg_results[name][qty] = float(np.mean(vals))
            std_results[name][qty] = float(np.std(vals))
            print(f"  {name} ({qty:2d} 题): {avg_results[name][qty]:.4f} ± {std_results[name][qty]:.4f}")

    return avg_results, std_results, raw_all


# ------------------------------------------------------------
# 绘图（含误差带）
# ------------------------------------------------------------


def plot_recovery_curve(avg_results: dict, std_results: dict,
                        save_path: Path, n_samples: int = 50) -> None:
    """
    绘制新生恢复折线图（含95%置信区间）
    分两张子图：DINA系列 vs NeuralCDM系列
    X 轴 = 题量，Y 轴 = 平均属性准确率
    误差带使用95%置信区间: 均值 ± 1.96 * (标准差 / √n)
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    quantities = sorted(avg_results['DINA'].keys())

    # DINA系列：DINA, G-DINA, wDINA
    dina_models = ['DINA', 'G-DINA', 'wDINA']
    dina_colors = ['#e74c3c', '#9b59b6', '#2ecc71']
    dina_markers = ['o', 'p', '^']

    # NeuralCDM系列：NeuralCDM, Conf-NeuralCDM
    neural_models = ['NeuralCDM', 'Conf-NeuralCDM']
    neural_colors = ['#3498db', '#f39c12']
    neural_markers = ['s', 'D']

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # 子图1：DINA系列
    ax1 = axes[0]
    for idx, name in enumerate(dina_models):
        accs = [avg_results[name][q] for q in quantities]
        stds = [std_results[name][q] for q in quantities]

        ax1.plot(quantities, accs, color=dina_colors[idx],
                marker=dina_markers[idx], linewidth=2, markersize=8,
                label=name, alpha=0.9, zorder=5)

        # 95%置信区间: 均值 ± 1.96 * SE
        accs_arr = np.array(accs)
        stds_arr = np.array(stds)
        ci_arr = 1.96 * stds_arr / np.sqrt(n_samples)
        ax1.fill_between(quantities,
                        accs_arr - ci_arr,
                        accs_arr + ci_arr,
                        color=dina_colors[idx], alpha=0.15)

        for q, a, s in zip(quantities, accs, stds):
            offset = 12 if idx % 2 == 0 else -16
            ax1.annotate(f'{a:.3f}', (q, a),
                        textcoords='offset points',
                        xytext=(6, offset),
                        ha='left', fontsize=7.5, color=dina_colors[idx],
                        alpha=0.85)

    ax1.set_xlabel('作答题目数量', fontsize=12)
    ax1.set_ylabel('平均属性分类准确率', fontsize=12)
    ax1.set_title('DINA系列模型', fontsize=13, fontweight='bold')
    ax1.set_xticks(quantities)
    ax1.set_ylim(0.4, 0.85)
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(alpha=0.3)
    ax1.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4)
    ax1.plot([0], [0.5], color='gray', marker='*', markersize=12, 
             label='零题基准', linestyle='none', zorder=6)
    ax1.annotate('0.500', (0, 0.5), textcoords='offset points',
                xytext=(8, 5), fontsize=8, color='gray')
    ax1.set_xlim(-5, quantities[-1] + 10)

    # 子图2：NeuralCDM系列
    ax2 = axes[1]
    for idx, name in enumerate(neural_models):
        accs = [avg_results[name][q] for q in quantities]
        stds = [std_results[name][q] for q in quantities]

        ax2.plot(quantities, accs, color=neural_colors[idx],
                marker=neural_markers[idx], linewidth=2, markersize=8,
                label=name, alpha=0.9, zorder=5)

        # 95%置信区间: 均值 ± 1.96 * SE
        accs_arr = np.array(accs)
        stds_arr = np.array(stds)
        ci_arr = 1.96 * stds_arr / np.sqrt(n_samples)
        ax2.fill_between(quantities,
                        accs_arr - ci_arr,
                        accs_arr + ci_arr,
                        color=neural_colors[idx], alpha=0.15)

        for q, a, s in zip(quantities, accs, stds):
            offset = 12 if idx % 2 == 0 else -16
            ax2.annotate(f'{a:.3f}', (q, a),
                        textcoords='offset points',
                        xytext=(6, offset),
                        ha='left', fontsize=7.5, color=neural_colors[idx],
                        alpha=0.85)

    ax2.set_xlabel('作答题目数量', fontsize=12)
    ax2.set_ylabel('平均属性分类准确率', fontsize=12)
    ax2.set_title('NeuralCDM系列模型', fontsize=13, fontweight='bold')
    ax2.set_xticks(quantities)
    ax2.set_ylim(0.4, 0.85)
    ax2.legend(fontsize=10, loc='lower right')
    ax2.grid(alpha=0.3)
    ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.4)
    ax2.plot([0], [0.5], color='gray', marker='*', markersize=12, 
             label='零题基准', linestyle='none', zorder=6)
    ax2.annotate('0.500', (0, 0.5), textcoords='offset points',
                xytext=(8, 5), fontsize=8, color='gray')
    ax2.set_xlim(-5, quantities[-1] + 10)

    fig.suptitle('新生冷启动：掌握向量恢复随题量变化', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存恢复曲线图 → {save_path}")


# ------------------------------------------------------------
# 主流程
# ------------------------------------------------------------


def main():
    print("=" * 50)
    print("  冷启动实验")
    print("=" * 50)

    # —— 实验 A：新题冷启动 ——
    new_item_result = run_new_item_experiment()

    out_dir = PROJECT_ROOT / 'outputs'
    out_dir.mkdir(parents=True, exist_ok=True)

    # 保存新题预测结果
    item_rows = []
    df_resp = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    student_ids = df_resp['student_id'].values
    for i, item_idx in enumerate(new_item_result['new_item_indices']):
        for sid, pred_wdina, pred_conf, true_resp in zip(
                student_ids,
                new_item_result['predictions_wdina'][:, i],
                new_item_result['predictions_conf'][:, i],
                new_item_result['true_responses'][:, i]):
            item_rows.append({
                'student_id': sid,
                'new_item_index': item_idx,
                'prediction_wdina': int(pred_wdina),
                'prediction_conf': int(pred_conf),
                'true_response': int(true_resp),
            })
    df_new_items = pd.DataFrame(item_rows)
    csv_new_items = out_dir / 'cold_start_new_items.csv'
    df_new_items.to_csv(csv_new_items, index=False, encoding='utf-8')
    print(f"\n  已保存新题预测结果 → {csv_new_items}")

    # 绘制新题冷启动柱状图
    fig_dir = PROJECT_ROOT / 'outputs' / 'figures'
    fig_path_new_items = fig_dir / 'cold_start_new_items.png'
    plot_new_item_comparison(new_item_result, fig_path_new_items)

    # —— 实验 B：新生冷启动 ——
    avg_results, std_results, raw_all = run_new_student_experiment()
    quantities = sorted(avg_results['DINA'].keys())

    # 保存新生诊断结果
    rows = []
    for model_name in ['DINA', 'G-DINA', 'wDINA', 'NeuralCDM', 'Conf-NeuralCDM']:
        for qty in quantities:
            vals = raw_all[model_name][qty]
            for v in vals:
                rows.append({
                    'model': model_name,
                    'n_items': qty,
                    'attr_accuracy': round(v, 4),
                })
    df_students = pd.DataFrame(rows)
    csv_students = out_dir / 'cold_start_new_students.csv'
    df_students.to_csv(csv_students, index=False, encoding='utf-8')
    print(f"  已保存新生诊断结果 → {csv_students}")

    # 打印汇总表格
    print()
    header_q = ''.join(f'{q:<10s}' for q in [f'{q}题' for q in quantities])
    print("=" * 65)
    print(f"  {'模型':<18s}  {header_q}")
    print("-" * 65)
    for name in ['DINA', 'G-DINA', 'wDINA', 'NeuralCDM', 'Conf-NeuralCDM']:
        vals = '  '.join(f'{avg_results[name][q]:.4f}±{std_results[name][q]:.4f}'
                         for q in quantities)
        print(f"  {name:<18s}  {vals}")
    print("=" * 65)

    # 绘制折线图
    fig_path = fig_dir / 'cold_start_recovery.png'
    plot_recovery_curve(avg_results, std_results, fig_path)

    print("\n冷启动实验完成")


if __name__ == '__main__':
    main()
