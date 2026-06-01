"""
θ 恢复实验
===========
通过比较诊断模型预测概率 P_pred 与 IRT 3PL 真实概率 P_irt，评估 LLM 构建的 Q 矩阵质量。

核心逻辑:
  RMSE 越低 → 诊断模型越接近 IRT 机制 → LLM 构建的 Q 矩阵越好

计算方法:
  1. P_irt = c + (1-c) / (1 + exp(-1.7 × (a·θ - b)))
  2. DINA/wDINA: P_pred = (1-s)^η × g^(1-η), η 由 Q 和 mastery_bin 计算
  3. NeuralCDM/Conf-NeuralCDM: 加载最佳模型，前向传播得到 P_pred
  4. RMSE + θ 排序一致性 (Spearman)
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ─────────────────────────────────────────────────────────────
# 路径设置
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

from cdm.neural_cdm import NeuralCDMv2
from cdm.conf_neural_cdm import ConfNeuralCDM
from cdm.gdina import generate_all_patterns

DEVICE = torch.device('cpu')
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']


# ─────────────────────────────────────────────────────────────
# 数据加载
# ─────────────────────────────────────────────────────────────


def load_theta() -> np.ndarray:
    """加载学生 θ 向量 (N, 3)"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_theta.csv')
    return df[['theta1', 'theta2', 'theta3']].values


def load_item_params() -> tuple:
    """加载 IRT 题目参数

    返回:
        a — (J, 3) 区分度
        b — (J,) 难度
        c — (J,) 猜测系数
    """
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'item_params.csv')
    a = df[['a1', 'a2', 'a3']].values
    b = df['b'].values
    c = df['c'].values
    return a, b, c


def load_responses() -> tuple:
    """加载响应矩阵和 item_ids"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in df.columns if c != 'student_id']
    R = df[item_ids].values
    return R, item_ids


def load_mastery_prob(model_name: str) -> np.ndarray:
    """加载模型掌握概率 (N, K)"""
    path = PROJECT_ROOT / 'outputs' / f'{model_name}_mastery_prob.csv'
    df = pd.read_csv(path)
    return df[ATTR_NAMES].values


def load_params(model_name: str) -> tuple:
    """加载 EM 模型的 s, g 参数

    返回:
        s — (J,)
        g — (J,)
    """
    path = PROJECT_ROOT / 'outputs' / f'{model_name}_params.csv'
    df = pd.read_csv(path)
    return df['s'].values, df['g'].values


# ─────────────────────────────────────────────────────────────
# IRT 真实概率
# ─────────────────────────────────────────────────────────────


def compute_p_irt(theta: np.ndarray, a: np.ndarray,
                   b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """计算 IRT 3PL 真实概率

    P = c + (1-c) / (1 + exp(-D × (a·θ - b)))
    其中 D = 1.7

    参数:
        theta — (N, 3) 学生能力
        a     — (J, 3) 区分度
        b     — (J,) 难度
        c     — (J,) 猜测系数

    返回:
        P_irt — (N, J) 真实答对概率
    """
    D = 1.7
    # a·θ: (N, J) = (N, 3) @ (3, J)
    logit = theta @ a.T - b[None, :]  # (N, J)
    p = c[None, :] + (1 - c[None, :]) / (1 + np.exp(-D * logit))
    return p


# ─────────────────────────────────────────────────────────────
# 模型预测概率
# ─────────────────────────────────────────────────────────────


def compute_p_pred_dina(R: np.ndarray, Q: np.ndarray,
                         mastery_prob: np.ndarray,
                         s: np.ndarray, g: np.ndarray) -> np.ndarray:
    """计算 DINA/wDINA 预测概率

    P_pred = (1-s)^η × g^(1-η) = (1-s) × η + g × (1-η)

    参数:
        R            — (N, J) 响应矩阵 (仅用于获取 N, J)
        Q            — (J, K) Q 矩阵
        mastery_prob — (N, K) 连续掌握概率
        s            — (J,) 失误率
        g            — (J,) 猜测率

    返回:
        P_pred — (N, J) 预测答对概率
    """
    N, J = R.shape
    mastery_bin = (mastery_prob >= 0.5).astype(bool)

    # 理想响应 η = (~Q | mastery).all()
    Q_bool = Q.astype(bool)
    mastered = mastery_bin[:, None, :]  # (N, 1, K)
    needed = Q_bool[None, :, :]        # (1, J, K)
    eta = (~needed | mastered).all(axis=2)  # (N, J)

    P_pred = (1 - s[None, :]) * eta + g[None, :] * (~eta)
    return P_pred.astype(np.float32)


def compute_p_pred_wdina(R: np.ndarray, Q: np.ndarray,
                          soft_weights: np.ndarray,
                          mastery_prob: np.ndarray,
                          s: np.ndarray, g: np.ndarray) -> np.ndarray:
    """计算 wDINA 预测概率（连续η，使用软权重）

    公式: η_ij = ∏_k mastery_prob_ik ^ (Q_jk × c_jk)
          P_pred = (1-s) × η + g × (1-η)

    与 DINA 的区别:
      - 掌握概率不再二值化，直接用连续值
      - 使用 Q × c（软权重）而非硬 Q
      - η ∈ [0, 1] 连续，非 {0, 1} 离散值
    """
    EPS = 1e-8
    effective_w = Q * soft_weights                        # (J, K)
    log_mastery = np.log(np.clip(mastery_prob, EPS, 1))  # (N, K)
    log_eta = log_mastery @ effective_w.T                 # (N, J)
    eta = np.exp(log_eta)                                 # (N, J)
    P_pred = (1 - s[None, :]) * eta + g[None, :] * (1 - eta)
    return P_pred.astype(np.float32)


def compute_p_pred_gdina(R: np.ndarray, K: int) -> np.ndarray:
    """计算 G-DINA 预测概率

    G-DINA 使用简约模式映射，每道题目对属性模式有独立的成功概率。

    参数:
        R — (N, J) 响应矩阵（用于获取形状）
        K — 属性数

    返回:
        P_pred — (N, J) 预测答对概率
    """
    N, J = R.shape
    C = 2 ** K
    full_patterns = generate_all_patterns(K)

    item_params = np.load(PROJECT_ROOT / 'outputs' / 'gdina_item_params.npy', allow_pickle=True)
    reduced_maps = np.load(PROJECT_ROOT / 'outputs' / 'gdina_reduced_maps.npy', allow_pickle=True)
    post = np.load(PROJECT_ROOT / 'outputs' / 'gdina_post.npy')

    P_item = np.zeros((J, C))
    for j in range(J):
        P_item[j] = item_params[j][reduced_maps[j].astype(int)]

    P_pred = post @ P_item.T
    return P_pred.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# NeuralCDM 预测概率
# ─────────────────────────────────────────────────────────────


def compute_p_pred_neural(model_class, model_path: str,
                           Q: np.ndarray, N: int, J: int, K: int,
                           is_conf: bool = False) -> np.ndarray:
    """加载已训练的 NeuralCDM / Conf-NeuralCDM 并计算全部 (N×J) 预测概率

    参数:
        model_class — NeuralCDMv2 或 ConfNeuralCDM 类
        model_path  — .pth 权重路径
        Q           — (J, K) Q 矩阵或 Q_soft 矩阵
        N, J, K     — 学生数 / 题目数 / 属性数
        is_conf     — 是否为 ConfNeuralCDM（forward 返回 tuple）

    返回:
        P_pred — (N, J) 预测答对概率
    """
    model = model_class(N, J, K)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    q_t = torch.tensor(Q, dtype=torch.float32, device=DEVICE)
    if is_conf:
        model.soft_matrix.data.copy_(q_t)
    else:
        model.q_matrix.data.copy_(q_t)

    with torch.no_grad():
        sid = torch.arange(N, device=DEVICE)
        iid = torch.arange(J, device=DEVICE)
        s_grid = sid[:, None].expand(N, J).reshape(-1)
        i_grid = iid[None, :].expand(N, J).reshape(-1)

        out = model(s_grid, i_grid)
        if is_conf:
            out = out[0]
        P_pred = out.reshape(N, J).cpu().numpy()

    return P_pred.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# 评估指标
# ─────────────────────────────────────────────────────────────


def compute_rmse(P_pred: np.ndarray, P_irt: np.ndarray) -> float:
    """计算预测概率 RMSE"""
    return float(np.sqrt(((P_pred - P_irt) ** 2).mean()))


def compute_spearman(theta: np.ndarray, P_pred: np.ndarray) -> float:
    """计算 θ 排序一致性 (Spearman)

    比较按 θ_mean 排序与按模型预测正确率排序的斯皮尔曼相关性。
    """
    theta_mean = theta.mean(axis=1)
    pred_acc = P_pred.mean(axis=1)
    rho, _ = spearmanr(theta_mean, pred_acc)
    return float(rho)


# ─────────────────────────────────────────────────────────────
# 绘图
# ─────────────────────────────────────────────────────────────


def plot_scatter(results: dict, save_path: Path) -> None:
    """生成各模型散点对比图

    每个子图: x=P_irt, y=P_pred, 对角线参考线, 标注 RMSE
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model_names = ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']
    colors = ['#e74c3c', '#9b59b6', '#3498db', '#2ecc71', '#f39c12']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes_flat = axes.flatten()

    for idx, name in enumerate(model_names):
        ax = axes_flat[idx]

        P_pred = results[name]['P_pred']
        P_irt = results[name]['P_irt']
        rmse = results[name]['rmse']
        spearman = results[name]['spearman']
        recovery_rate = 1 - rmse

        ax.scatter(P_irt.ravel(), P_pred.ravel(), s=1, alpha=0.3,
                   color=colors[idx])

        lims = [0, 1]
        ax.plot(lims, lims, 'k--', linewidth=1, alpha=0.5)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('P_irt (IRT 3PL 真实概率)', fontsize=10)
        ax.set_ylabel('P_pred (诊断模型预测概率)', fontsize=10)
        ax.set_title(f'{name}  |  RMSE = {rmse:.4f}  |  恢复率 = {recovery_rate:.2%}', fontsize=12, fontweight='bold')

        ax.text(0.95, 0.05, f'ρ = {spearman:.4f}',
                transform=ax.transAxes, fontsize=10,
                ha='right', va='bottom',
                bbox=dict(boxstyle='round,pad=0.3',
                          facecolor='white', alpha=0.7))

        ax.grid(alpha=0.3)
        ax.set_aspect('equal')

    axes_flat[5].axis('off')

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存 θ 恢复散点图 → {save_path}")


# ─────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────


def main():
    print("=" * 55)
    print("  θ 恢复实验: 诊断模型 vs IRT 3PL 概率一致性")
    print("=" * 55)

    # 1. 加载数据
    print("\n正在加载数据...")
    theta = load_theta()
    a, b, c = load_item_params()
    R, item_ids = load_responses()
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)

    N, J = R.shape
    K = Q.shape[1]
    print(f"  学生: {N}, 题目: {J}, 属性: {K}")

    # 2. 计算 IRT 真实概率
    print("\n计算 IRT 3PL 真实概率...")
    P_irt = compute_p_irt(theta, a, b, c)
    print(f"  P_irt 范围: [{P_irt.min():.4f}, {P_irt.max():.4f}]")

    # 3. 计算各模型预测概率
    print("\n计算各模型预测概率...")
    results = {}

    # 3a) DINA
    print("  DINA ...")
    mastery_prob = load_mastery_prob('dina')
    s, g = load_params('dina')
    P_pred = compute_p_pred_dina(R, Q, mastery_prob, s, g)
    results['DINA'] = {
        'P_pred': P_pred, 'P_irt': P_irt,
        'rmse': compute_rmse(P_pred, P_irt),
        'spearman': compute_spearman(theta, P_pred),
    }

    # 3b) G-DINA
    print("  G-DINA ...")
    P_pred = compute_p_pred_gdina(R, K)
    results['G-DINA'] = {
        'P_pred': P_pred, 'P_irt': P_irt,
        'rmse': compute_rmse(P_pred, P_irt),
        'spearman': compute_spearman(theta, P_pred),
    }

    # 3c) NeuralCDM
    print("  NeuralCDM ...")
    P_pred = compute_p_pred_neural(
        NeuralCDMv2,
        str(PROJECT_ROOT / 'outputs' / 'neuralcdm_best.pth'),
        Q, N, J, K, is_conf=False)
    results['NeuralCDM'] = {
        'P_pred': P_pred, 'P_irt': P_irt,
        'rmse': compute_rmse(P_pred, P_irt),
        'spearman': compute_spearman(theta, P_pred),
    }

    # 3d) wDINA
    print("  wDINA ...")
    mastery_prob = load_mastery_prob('wdina')
    s, g = load_params('wdina')
    P_pred = compute_p_pred_wdina(R, Q, Q_soft, mastery_prob, s, g)
    results['wDINA'] = {
        'P_pred': P_pred, 'P_irt': P_irt,
        'rmse': compute_rmse(P_pred, P_irt),
        'spearman': compute_spearman(theta, P_pred),
    }

    # 3e) Conf-NeuralCDM
    print("  Conf-NeuralCDM ...")
    P_pred = compute_p_pred_neural(
        ConfNeuralCDM,
        str(PROJECT_ROOT / 'outputs' / 'conf_neuralcdm_best.pth'),
        Q_soft, N, J, K, is_conf=True)
    results['Conf-NeuralCDM'] = {
        'P_pred': P_pred, 'P_irt': P_irt,
        'rmse': compute_rmse(P_pred, P_irt),
        'spearman': compute_spearman(theta, P_pred),
    }

    # 4. 打印结果
    print()
    print("=" * 60)
    print(f"  {'模型':<18s}  {'RMSE':<10s}  {'θ排序一致性':<12s}")
    print("-" * 60)
    for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        r = results[name]
        print(f"  {name:<18s}  {r['rmse']:<10.4f}  {r['spearman']:<12.4f}")
    print("=" * 60)

    # 5. 保存数据表
    rows = []
    for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        r = results[name]
        rows.append({
            '模型': name,
            '预测概率RMSE': round(r['rmse'], 4),
            'θ排序一致性': round(r['spearman'], 4),
        })
    df = pd.DataFrame(rows)
    csv_path = PROJECT_ROOT / 'outputs' / 'theta_recovery.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"\n  已保存 θ 恢复数据表 → {csv_path}")

    # 6. 生成散点图
    print("\n正在生成散点对比图...")
    fig_path = PROJECT_ROOT / 'outputs' / 'figures' / 'theta_recovery_scatter.png'
    plot_scatter(results, fig_path)

    print("\nθ 恢复实验完成")


if __name__ == '__main__':
    main()
