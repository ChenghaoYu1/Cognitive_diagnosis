"""14
噪声鲁棒性实验
===============
验证在二值 Q 矩阵存在不同程度噪声时四个模型的鲁棒性差异。

核心假设:
  加权模型（wDINA、Conf-NeuralCDM）因软权重提供缓冲，
  其属性恢复率下降幅度应显著小于经典模型（DINA、NeuralCDM）。

实验设计:
  1. 对二值 Q 矩阵注入 0%/10%/20%/30% 随机翻转噪声
  2. 加权模型始终使用原始软权重，不受噪声影响
  3. 分别训练四个模型，计算平均属性分类准确率
  4. 输出对比表和折线图
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# ──────────────────────────────────────────────
# 路径设置
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim

from cdm.dina import em_train
from cdm.gdina import em_train_gdina
from cdm.wdina import em_train_weighted
from cdm.neural_cdm import NeuralCDMv2, extract_mastery as neural_extract
from cdm.conf_neural_cdm import ConfNeuralCDM, extract_mastery as conf_extract

# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────
RANDOM_SEED = 42
N_ATTRS = 6
BATCH_SIZE = 32
LR = 0.002
N_EPOCHS = 100
DEVICE = torch.device('cpu')
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']

torch.manual_seed(RANDOM_SEED)


# ──────────────────────────────────────────────
# 噪声注入
# ──────────────────────────────────────────────


def inject_noise(Q: np.ndarray, level: int, seed: int) -> np.ndarray:
    """对二值 Q 矩阵注入随机翻转噪声

    参数:
        Q     — (J, K) 原始二值 Q 矩阵
        level — 噪声百分比 (0, 10, 20, 30)
        seed  — 随机种子

    返回:
        Q_noisy — (J, K) 污染后的 Q 矩阵
    """
    np.random.seed(seed)
    Q_noisy = Q.copy().astype(int)
    J, K = Q_noisy.shape
    n_total = J * K
    n_flip = int(n_total * level / 100)

    indices = np.random.choice(n_total, n_flip, replace=False)
    rows = indices // K
    cols = indices % K

    Q_noisy[rows, cols] = 1 - Q_noisy[rows, cols]
    return Q_noisy.astype(np.float32)


def inject_soft_noise(Q_soft: np.ndarray, level: int, seed: int) -> np.ndarray:
    """对软权重矩阵注入噪声

    策略：软权重值按噪声比例衰减，模拟LLM标注不确定性增加

    参数:
        Q_soft — (J, K) 原始软权重矩阵
        level  — 噪声百分比 (0, 10, 20, 30)
        seed   — 随机种子

    返回:
        Q_soft_noisy — (J, K) 污染后的软权重矩阵
    """
    np.random.seed(seed)
    Q_soft_noisy = Q_soft.copy()

    if level == 0:
        return Q_soft_noisy

    decay = 1.0 - level / 100.0 * 0.5
    Q_soft_noisy = Q_soft_noisy * decay + 0.5 * (1 - decay)

    noise = np.random.normal(0, level / 100.0 * 0.1, Q_soft.shape)
    Q_soft_noisy = np.clip(Q_soft_noisy + noise, 0.0, 1.0)

    return Q_soft_noisy.astype(np.float32)


# ──────────────────────────────────────────────
# 单个模型训练
# ──────────────────────────────────────────────


def train_dina(R: np.ndarray, Q: np.ndarray,
               K: int) -> np.ndarray:
    """训练 DINA 并返回连续掌握概率"""
    _, _, _, mastery_prob = em_train(R, Q, K)
    return mastery_prob


def train_gdina(R: np.ndarray, Q: np.ndarray,
                K: int) -> np.ndarray:
    """训练 G-DINA 并返回连续掌握概率"""
    _, _, _, mastery_prob = em_train_gdina(R, Q, K)
    return mastery_prob


def train_wdina(R: np.ndarray, Q: np.ndarray,
                soft_weights: np.ndarray,
                K: int) -> np.ndarray:
    """训练 wDINA 并返回连续掌握概率"""
    _, _, _, mastery_prob = em_train_weighted(R, Q, soft_weights, K)
    return mastery_prob


def train_neuralcdm(R: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """训练 NeuralCDM v2 并返回连续掌握概率"""
    N, J = R.shape
    K = Q.shape[1]

    model = NeuralCDMv2(N, J, K).to(DEVICE)
    model.q_matrix = torch.from_numpy(Q).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.BCELoss()

    # 准备训练数据：所有 (学生, 题目) 三元组
    s = np.repeat(np.arange(N), J)
    i = np.tile(np.arange(J), N)
    r = R.ravel()

    s_t = torch.tensor(s, device=DEVICE)
    i_t = torch.tensor(i, device=DEVICE)
    r_t = torch.tensor(r, device=DEVICE).float()

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        perm = torch.randperm(N * J, device=DEVICE)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, N * J, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            pred = model(s_t[idx], i_t[idx])
            loss = criterion(pred, r_t[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        if epoch % 20 == 0:
            print(f"    Epoch {epoch:4d}/{N_EPOCHS}  loss={total_loss / n_batches:.6f}")

    return neural_extract(model)


def train_conf_neuralcdm(R: np.ndarray, soft_weights: np.ndarray) -> np.ndarray:
    """训练 Conf-NeuralCDM 并返回连续掌握概率"""
    N, J = R.shape
    K = soft_weights.shape[1]

    model = ConfNeuralCDM(N, J, K).to(DEVICE)
    model.soft_matrix = torch.from_numpy(soft_weights).to(DEVICE)

    optimizer = optim.Adam([
        {'params': model.student_emb.parameters(), 'lr': LR * 5},
        {'params': model.slip_emb.parameters(), 'lr': LR},
        {'params': model.guess_emb.parameters(), 'lr': LR},
    ])
    criterion = nn.BCELoss()

    s = np.repeat(np.arange(N), J)
    i = np.tile(np.arange(J), N)
    r = R.ravel()

    s_t = torch.tensor(s, device=DEVICE)
    i_t = torch.tensor(i, device=DEVICE)
    r_t = torch.tensor(r, device=DEVICE).float()

    for epoch in range(1, N_EPOCHS + 1):
        model.train()
        perm = torch.randperm(N * J, device=DEVICE)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, N * J, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            pred, _ = model(s_t[idx], i_t[idx])
            loss = criterion(pred, r_t[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        if epoch % 20 == 0:
            print(f"    Epoch {epoch:4d}/{N_EPOCHS}  loss={total_loss / n_batches:.6f}")

    return conf_extract(model)


# ──────────────────────────────────────────────
# 评估
# ──────────────────────────────────────────────


def compute_attr_acc(mastery_prob: np.ndarray,
                     true_mastery: np.ndarray) -> float:
    """计算平均属性分类准确率"""
    mastery_bin = (mastery_prob >= 0.5).astype(int)
    acc_per_attr = (mastery_bin == true_mastery).mean(axis=0)
    return float(acc_per_attr.mean()), acc_per_attr


# ──────────────────────────────────────────────
# 绘图
# ──────────────────────────────────────────────


def plot_noise_curves(results: dict, save_path: Path) -> None:
    """绘制噪声鲁棒性折线图

    参数:
        results  — {model_name: [(noise_level, acc), ...]}
        save_path — 图片保存路径
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    styles = {
        'DINA':           {'color': '#e74c3c', 'marker': 'o', 'linestyle': '-',  'linewidth': 2},
        'G-DINA':         {'color': '#9b59b6', 'marker': 'D', 'linestyle': '-',  'linewidth': 2},
        'NeuralCDM':      {'color': '#3498db', 'marker': 's', 'linestyle': '-',  'linewidth': 2},
        'wDINA':          {'color': '#e74c3c', 'marker': 'o', 'linestyle': '--', 'linewidth': 2},
        'Conf-NeuralCDM': {'color': '#3498db', 'marker': 's', 'linestyle': '--', 'linewidth': 2},
    }

    noise_levels = sorted(set(entry[0] for entries in results.values() for entry in entries))

    for model_name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        if model_name not in results:
            continue
        entries = sorted(results[model_name], key=lambda x: x[0])
        levels = [e[0] for e in entries]
        accs = [e[1] for e in entries]
        style = styles[model_name]
        ax.plot(levels, accs, label=model_name,
                color=style['color'], marker=style['marker'],
                linestyle=style['linestyle'], linewidth=style['linewidth'],
                markersize=8)

        # 数据点标注
        for lv, acc in zip(levels, accs):
            ax.annotate(f'{acc:.3f}', (lv, acc),
                        textcoords="offset points", xytext=(0, 10),
                        ha='center', fontsize=9, color=style['color'])

    ax.set_xlabel('噪声比例', fontsize=12)
    ax.set_ylabel('平均属性分类准确率', fontsize=12)
    ax.set_title('Q矩阵噪声鲁棒性对比', fontsize=14, fontweight='bold')
    ax.set_xticks(noise_levels)
    ax.set_xticklabels([f'{l}%' for l in noise_levels], fontsize=11)
    ax.set_ylim(0.3, 0.7)
    ax.legend(fontsize=11, loc='lower left')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存噪声鲁棒性曲线图 → {save_path}")


# ──────────────────────────────────────────────
# 主实验流程
# ──────────────────────────────────────────────


def run_noise_experiment(Q_clean: np.ndarray, Q_soft: np.ndarray,
                         R: np.ndarray, true_mastery: np.ndarray,
                         noise_levels: list[int]) -> dict:
    """运行完整噪声鲁棒性实验

    参数:
        Q_clean      — (J, K) 原始二值 Q 矩阵
        Q_soft       — (J, K) 原始软权重矩阵
        R            — (N, J) 作答矩阵
        true_mastery — (N, K) 真实掌握向量
        noise_levels — 噪声百分比列表

    返回:
        results — {model_name: [(noise_level, avg_attr_acc), ...]}
    """
    results = {name: [] for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']}
    baseline = {}
    K = Q_clean.shape[1]

    for level in noise_levels:
        print(f"\n{'=' * 55}")
        print(f"  噪声等级: {level}%")
        print(f"{'=' * 55}")

        if level == 0:
            Q_noisy = Q_clean.copy()
            Q_soft_noisy = Q_soft.copy()
        else:
            seed = RANDOM_SEED * level
            Q_noisy = inject_noise(Q_clean, level, seed)
            Q_soft_noisy = inject_soft_noise(Q_soft, level, seed)

        out_dir = PROJECT_ROOT / 'outputs'
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / f'q_noisy_{level}.npy', Q_noisy)

        for model_name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
            print(f"\n  训练 {model_name} ...")

            if model_name == 'DINA':
                mastery = train_dina(R, Q_noisy, K)
            elif model_name == 'G-DINA':
                mastery = train_gdina(R, Q_noisy, K)
            elif model_name == 'NeuralCDM':
                mastery = train_neuralcdm(R, Q_noisy)
            elif model_name == 'wDINA':
                mastery = train_wdina(R, Q_noisy, Q_soft_noisy, K)
            else:
                mastery = train_conf_neuralcdm(R, Q_soft_noisy)

            acc, per_attr = compute_attr_acc(mastery, true_mastery)
            results[model_name].append((level, acc))

            if level == 0:
                baseline[model_name] = acc
                drop_str = "(基准)"
            else:
                drop = (baseline[model_name] - acc) / baseline[model_name] * 100
                drop_str = f"(下降 {drop:.1f}%)"

            attr_str = ', '.join(f'{a:.3f}' for a in per_attr)
            print(f"  {model_name:15s}: 属性准确率 = {acc:.4f} {drop_str}")
            print(f"                   per-attr: [{attr_str}]")

    return results


def print_ranking(results: dict) -> None:
    """打印鲁棒性排名

    计算各模型从 0% 到最高噪声等级的准确率总下降幅度
    """
    noise_levels = sorted(set(entry[0] for entries in results.values() for entry in entries))
    max_level = noise_levels[-1] if noise_levels else 0

    total_drops = {}
    for model_name, entries in results.items():
        entries_dict = dict(entries)
        if 0 in entries_dict and max_level in entries_dict and entries_dict[0] > 0:
            drop = (entries_dict[0] - entries_dict[max_level]) / entries_dict[0] * 100
        else:
            drop = float('inf')
        total_drops[model_name] = drop

    print(f"\n\n{'=' * 55}")
    print("  鲁棒性排名（从高到低）")
    print(f"{'=' * 55}")
    for rank, (model_name, drop) in enumerate(
            sorted(total_drops.items(), key=lambda x: x[1]), 1):
        print(f"  {rank}. {model_name:15s}  (总下降: {drop:.1f}%)")
    print(f"{'=' * 55}\n")


# ──────────────────────────────────────────────
# 主入口
# ──────────────────────────────────────────────


def main():
    print("=" * 55)
    print("  Q矩阵噪声鲁棒性实验")
    print("=" * 55)

    # 1. 加载数据
    print("\n正在加载数据...")
    resp_df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids].values.astype(np.float32)

    true_df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv')
    true_mastery = true_df[ATTR_NAMES].values

    Q_clean = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)

    N, J = R.shape
    K = Q_clean.shape[1]
    print(f"  学生: {N}, 题目: {J}, 属性: {K}")
    print(f"  Q 矩阵非零比例: {Q_clean.mean():.2%}")
    print(f"  软权重取值: {sorted(set(Q_soft.flatten()))}")

    # 2. 运行实验
    noise_levels = [0, 10, 20, 30]
    results = run_noise_experiment(Q_clean, Q_soft, R, true_mastery, noise_levels)

    # 3. 输出数据表
    csv_path = PROJECT_ROOT / 'outputs' / 'noise_robustness.csv'
    rows = []
    for level in noise_levels:
        row = {'noise_level': level}
        for model_name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
            entries_dict = dict(results[model_name])
            row[f'{model_name}_attr_acc'] = f"{entries_dict.get(level, 0):.4f}"
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"\n  已保存噪声鲁棒性数据表 → {csv_path}")

    # 4. 打印排名
    print_ranking(results)

    # 5. 生成折线图
    print("正在生成噪声鲁棒性曲线图...")
    fig_path = PROJECT_ROOT / 'outputs' / 'figures' / 'noise_robustness.png'
    plot_noise_curves(results, fig_path)

    print("噪声鲁棒性实验完成")


if __name__ == '__main__':
    main()
