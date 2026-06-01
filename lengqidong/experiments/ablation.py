"""
消融实验: 移除 LLM 软权重对诊断模型的影响
============================================
这组移除或替换软权重，对比 RMSE 和属性分类准确率的变化，
同时验证软权重在噪声场景下的保护作用。
消融条件:
  A0: 完整模型（基准）
  A1: wDINA 移除软权重（soft_weights 全部置为 1.0）
  A2: Conf-NeuralCDM 移除软权重（输入替换为二值 Q）
  A3: wDINA 移除软权重 + 20% Q 噪声
  A4: Conf-NeuralCDM 移除软权重 + 20% Q 噪声
  A5: 单层 Prompt Q 矩阵（消融链式推理，见 ablation_chain_reasoning.py）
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

# ─────────────────────────────────────────────────────────────
# 路径设置
# ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cdm.wdina import (
    em_train_weighted, generate_all_patterns_weighted,
    compute_ideal_response_weighted, e_step_weighted, m_step_weighted)
from cdm.dina import em_train
from cdm.conf_neural_cdm import ConfNeuralCDM
from cdm.neural_cdm import NeuralCDMv2
from experiments.theta_recovery import (
    load_theta, load_item_params, load_responses,
    load_mastery_prob, load_params,
    compute_p_irt, compute_p_pred_dina, compute_p_pred_wdina,
    compute_rmse)

DEVICE = torch.device('cpu')
RANDOM_SEED = 42
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
CONF_EPOCHS = 100
CONF_BATCH_SIZE = 32
CONF_LR = 0.01
CONF_WEIGHT_DECAY = 0.0
CONF_VAL_SPLIT = 0.2

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ─────────────────────────────────────────────────────────────
# 数据加载
# ─────────────────────────────────────────────────────────────


def load_true_mastery() -> np.ndarray:
    """加载真实掌握向量 (N, K)"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv')
    return df[ATTR_NAMES].values


def inject_q_noise(Q: np.ndarray, noise_ratio: float = 0.2,
                   seed: int = RANDOM_SEED) -> np.ndarray:
    """在 Q 矩阵中随机翻转 noise_ratio 比例的元素
    随机选中的位置 0 → 1, 1 → 0
    """
    rng = np.random.RandomState(seed)
    Q_noisy = Q.copy().astype(int)
    mask = rng.random(Q_noisy.shape) < noise_ratio
    Q_noisy[mask] = 1 - Q_noisy[mask]
    return Q_noisy.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# 训练辅助函数
# ─────────────────────────────────────────────────────────────


def train_test_split_manual(arr, test_size, seed):
    """简化的手动训练/验证集划分"""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(arr))
    split = int(len(arr) * (1 - test_size))
    return arr[perm[:split]], arr[perm[split:]]


def train_conf_neuralcdm(R: np.ndarray, Q_input: np.ndarray,
                         N: int, J: int, K: int,
                         epochs: int = CONF_EPOCHS) -> ConfNeuralCDM:
    """训练一个 Conf-NeuralCDM 模型（使用指定 Q_input 替代默认 Q_soft）

    参数:
        R       — (N, J) 作答矩阵
        Q_input — (J, K) 模型输入矩阵（硬 Q 或 Q_soft）
        N, J, K — 维度
        epochs  — 训练轮数

    返回:
        训练好的 ConfNeuralCDM 模型（最佳验证 ACC 版本）
    """
    stu_ids = np.arange(N)
    train_idx, val_idx = train_test_split_manual(
        stu_ids, test_size=CONF_VAL_SPLIT, seed=RANDOM_SEED)

    def make_triples(indices):
        s = np.repeat(indices, J)
        i = np.tile(np.arange(J), len(indices))
        r = R[indices].ravel().astype(np.float32)
        return s, i, r

    tr_s, tr_i, tr_r = make_triples(train_idx)
    va_s, va_i, va_r = make_triples(val_idx)

    tr_s = torch.tensor(tr_s, device=DEVICE)
    tr_i = torch.tensor(tr_i, device=DEVICE)
    tr_r = torch.tensor(tr_r, device=DEVICE)
    va_s = torch.tensor(va_s, device=DEVICE)
    va_i = torch.tensor(va_i, device=DEVICE)
    va_r = torch.tensor(va_r, device=DEVICE)

    model = ConfNeuralCDM(N, J, K).to(DEVICE)
    model.soft_matrix.data = torch.tensor(Q_input, dtype=torch.float32,
                                          device=DEVICE)

    optimizer = optim.Adam([
        {'params': model.student_emb.parameters(), 'lr': CONF_LR * 5},
        {'params': model.slip_emb.parameters(), 'lr': CONF_LR},
        {'params': model.guess_emb.parameters(), 'lr': CONF_LR},
    ], weight_decay=CONF_WEIGHT_DECAY)

    criterion = nn.BCELoss()
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_s), device=DEVICE)
        for start in range(0, len(tr_s), CONF_BATCH_SIZE):
            idx = perm[start:start + CONF_BATCH_SIZE]
            pred, _ = model(tr_s[idx], tr_i[idx])
            loss = criterion(pred, tr_r[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for start in range(0, len(va_s), CONF_BATCH_SIZE):
                end = start + CONF_BATCH_SIZE
                pred, _ = model(va_s[start:end], va_i[start:end])
                pred_bin = (pred >= 0.5).float()
                correct += (pred_bin == va_r[start:end]).sum().item()
                total += len(va_r[start:end])
        val_acc = correct / total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict().copy()

        if epoch % 20 == 0 or epoch == 1 or epoch == epochs:
            print(f"    Epoch {epoch:4d}/{epochs}  val_acc={val_acc:.4f}  "
                  f"best={best_val_acc:.4f}")

    model.load_state_dict(best_state)
    return model


def extract_mastery_from_model(model: ConfNeuralCDM) -> np.ndarray:
    """从 ConfNeuralCDM 提取连续掌握概率"""
    model.eval()
    with torch.no_grad():
        alpha = torch.sigmoid(model.student_emb.weight)
    return alpha.cpu().numpy()


def predict_with_model(model: nn.Module, N: int, J: int,
                       is_conf: bool = True) -> np.ndarray:
    """使用已加载的模型计算全部 (N×J) 预测概率"""
    model.eval()
    with torch.no_grad():
        sid = torch.arange(N, device=DEVICE)
        iid = torch.arange(J, device=DEVICE)
        s_grid = sid[:, None].expand(N, J).reshape(-1)
        i_grid = iid[None, :].expand(N, J).reshape(-1)
        out = model(s_grid, i_grid)
        if is_conf:
            out = out[0]
        return out.reshape(N, J).cpu().numpy().astype(np.float32)


# ─────────────────────────────────────────────────────────────
# 核心消融函数
# ─────────────────────────────────────────────────────────────


def run_ablation(condition_name: str, model_type: str,
                 replace_soft: bool = False,
                 inject_noise: bool = False) -> dict:
    """运行单个消融条件并返回评估指标

    参数:
        condition_name — 条件编号 ('A0', 'A1', ...)
        model_type      — 'wdina' 或 'conf_neural'
        replace_soft    — 是否移除软权重
        inject_noise    — 是否在 Q 中注入 20% 噪声

    返回:
        {
            'condition': 条件编号,
            'description': 条件描述,
            'model': 模型名
            'rmse': 预测概率 RMSE,
            'attr_acc': 属性分类准确率,
        }
    """
    print(f"\n{'='*55}")
    print(f"  运行消融条件: {condition_name}")
    print(f"  模型: {model_type}, 移除软权重: {replace_soft}, 噪声: {inject_noise}")
    print(f"{'='*55}")

    # 1. 加载基础数据
    theta = load_theta()
    a, b, c = load_item_params()
    R, item_ids = load_responses()
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)
    true_mastery = load_true_mastery()

    N, J = R.shape
    K = Q.shape[1]

    # 2. 计算 IRT 真实概率
    P_irt = compute_p_irt(theta, a, b, c)

    # 3. 根据消融条件修改配置
    if inject_noise:
        Q_used = inject_q_noise(Q, noise_ratio=0.2, seed=RANDOM_SEED)
    else:
        Q_used = Q.copy()

    if replace_soft:
        soft_weights_used = np.ones_like(Q_soft, dtype=np.float32)
    else:
        soft_weights_used = Q_soft.copy()

    # 4. 模型训练与预测
    if model_type == 'wdina':
        if condition_name == 'A0' and not replace_soft and not inject_noise:
            # A0: 使用已训练的 wDINA 参数（不做任何修改）
            print("  加载已训练的 wDINA 参数...")
            mastery_prob = load_mastery_prob('wdina')
            s, g = load_params('wdina')
        else:
            # 重新训练 wDINA
            print("  EM 训练 wDINA ...")
            s, g, pi, mastery_prob = em_train_weighted(
                R, Q_used, soft_weights_used, K)

        # 计算预测概率
        if replace_soft:
            # 软权重被移除 → 使用标准 DINA 推理
            P_pred = compute_p_pred_dina(R, Q_used, mastery_prob, s, g)
        else:
            P_pred = compute_p_pred_wdina(R, Q_used, soft_weights_used,
                                          mastery_prob, s, g)

        model_label = 'wDINA'

    elif model_type == 'conf_neural':
        if condition_name == 'A0' and not replace_soft and not inject_noise:
            # A0: 使用已训练的 Conf-NeuralCDM
            print("  加载已训练的 Conf-NeuralCDM...")
            model = ConfNeuralCDM(N, J, K)
            model_path = PROJECT_ROOT / 'outputs' / 'conf_neuralcdm_best.pth'
            model.load_state_dict(torch.load(str(model_path), map_location=DEVICE))
            model.soft_matrix.data.copy_(torch.tensor(soft_weights_used, dtype=torch.float32))
            P_pred = predict_with_model(model, N, J, is_conf=True)
            mastery_prob = extract_mastery_from_model(model)
        else:
            # 重新训练 Conf-NeuralCDM
            print("  训练 Conf-NeuralCDM ...")
            Q_input = Q_used if replace_soft else soft_weights_used
            model = train_conf_neuralcdm(R, Q_input, N, J, K, epochs=CONF_EPOCHS)
            P_pred = predict_with_model(model, N, J, is_conf=True)
            mastery_prob = extract_mastery_from_model(model)

        model_label = 'Conf-NeuralCDM'

    # 5. 计算评估指标
    rmse = compute_rmse(P_pred, P_irt)

    # 属性分类准确率（仅当 mastery_prob 可用时）
    if mastery_prob is not None:
        mastery_bin = (mastery_prob >= 0.5).astype(int)
        attr_acc = float((mastery_bin == true_mastery).mean())
    else:
        attr_acc = float('nan')

    # 6. 构建描述
    desc_parts = []
    if condition_name == 'A0':
        desc = '完整模型（基准）'
    else:
        if replace_soft:
            desc_parts.append('移除软权重')
        if inject_noise:
            desc_parts.append('+20%噪声')
        desc = ' '.join(desc_parts)

    result = {
        'condition': condition_name,
        'description': desc,
        'model': model_label,
        'rmse': round(rmse, 4),
        'attr_acc': round(attr_acc, 4),
    }

    print(f"  → RMSE = {rmse:.4f}, 属性准确率 = {attr_acc:.4f}")
    return result


# ─────────────────────────────────────────────────────────────
# 结果保存
# ─────────────────────────────────────────────────────────────


def save_results(results: list, path: Path) -> None:
    """将消融结果保存为 CSV"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    cols = ['condition', 'description', 'model', 'rmse', 'attr_acc']
    df[cols].to_csv(path, index=False, encoding='utf-8')
    print(f"\n  已保存消融结果表 → {path}")


# ─────────────────────────────────────────────────────────────
# 绘图
# ─────────────────────────────────────────────────────────────


def plot_ablation(results: list, save_path: Path) -> None:
    """生成消融对比图（以子图并排：wDINA 系列 vs Conf-NeuralCDM 系列）"""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # 提取 wDINA 和 Conf-NeuralCDM 的结果
    wdina_results = [r for r in results if r['model'] == 'wDINA']
    conf_results = [r for r in results if r['model'] == 'Conf-NeuralCDM']

    colors_wdina = ['#2ecc71', '#95a5a6', '#e74c3c']
    colors_conf = ['#f39c12', '#95a5a6', '#e74c3c']

    def draw_subplot(ax, data, colors, title):
        names = [f"{r['condition']} ({r['description']})" for r in data]
        rmse_vals = [r['rmse'] for r in data]
        x = np.arange(len(data))
        bars = ax.bar(x, rmse_vals, color=colors, width=0.5, edgecolor='gray')
        for xi, val, bar in zip(x, rmse_vals, bars):
            ax.text(xi, val + 0.005, f'{val:.4f}',
                    ha='center', va='bottom', fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, 0.35)
        ax.set_ylabel('RMSE', fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

    draw_subplot(ax1, wdina_results, colors_wdina,
                 'wDINA 消融系列')
    draw_subplot(ax2, conf_results, colors_conf,
                 'Conf-NeuralCDM 消融系列')

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存消融对比图 → {save_path}")


# ─────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────


def main():
    print("=" * 50)
    print("  消融实验: 移除 LLM 软权重影响")
    print("=" * 50)

    # 定义消融条件
    conditions = [
        ('A0', 'wdina',   False, False),
        ('A1', 'wdina',   True,  False),
        ('A3', 'wdina',   True,  True),
        ('A0', 'conf_neural', False, False),
        ('A2', 'conf_neural', True,  False),
        ('A4', 'conf_neural', True,  True),
    ]

    results = []
    for cond_name, model_type, replace_soft, inject_noise in conditions:
        r = run_ablation(cond_name, model_type, replace_soft, inject_noise)
        results.append(r)

    # 打印结果表
    print()
    print("=" * 60)
    print(f"  {'条件':<6s}  {'模型':<18s}  {'RMSE':<8s}  {'属性准确率':<10s}")
    print("-" * 60)
    for r in results:
        desc_short = r['description'][:12]
        print(f"  {r['condition']:<4s}  {r['model']:<18s}  "
              f"{r['rmse']:<8.4f}  {r['attr_acc']:<10.4f}")
    print("=" * 60)

    # 计算软权重影响度（RMSE 增幅）
    print("\n软权重影响度（RMSE 增幅）：")
    # wDINA
    r0_w = next(r for r in results if r['condition'] == 'A0' and r['model'] == 'wDINA')
    r1_w = next(r for r in results if r['condition'] == 'A1' and r['model'] == 'wDINA')
    r3_w = next(r for r in results if r['condition'] == 'A3' and r['model'] == 'wDINA')
    pct_clean_w = (r1_w['rmse'] - r0_w['rmse']) / r0_w['rmse'] * 100
    pct_noise_w = (r3_w['rmse'] - r0_w['rmse']) / r0_w['rmse'] * 100
    print(f"  wDINA 干净场景: +{pct_clean_w:+.2f}%")
    print(f"  wDINA 噪声场景: +{pct_noise_w:+.2f}%")

    # Conf-NeuralCDM
    r0_c = next(r for r in results if r['condition'] == 'A0' and r['model'] == 'Conf-NeuralCDM')
    r2_c = next(r for r in results if r['condition'] == 'A2' and r['model'] == 'Conf-NeuralCDM')
    r4_c = next(r for r in results if r['condition'] == 'A4' and r['model'] == 'Conf-NeuralCDM')
    pct_clean_c = (r2_c['rmse'] - r0_c['rmse']) / r0_c['rmse'] * 100
    pct_noise_c = (r4_c['rmse'] - r0_c['rmse']) / r0_c['rmse'] * 100
    print(f"  Conf-NeuralCDM 干净场景: +{pct_clean_c:+.2f}%")
    print(f"  Conf-NeuralCDM 噪声场景: +{pct_noise_c:+.2f}%")

    # 保存结果
    csv_path = PROJECT_ROOT / 'outputs' / 'ablation_results.csv'
    save_results(results, csv_path)

    # 生成对比图
    fig_path = PROJECT_ROOT / 'outputs' / 'figures' / 'ablation_comparison.png'
    plot_ablation(results, fig_path)

    print("\n消融实验完成")


if __name__ == '__main__':
    main()
