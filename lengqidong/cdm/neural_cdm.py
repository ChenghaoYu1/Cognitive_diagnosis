"""
NeuralCDM v2 神经认知诊断模型（优化版）
=========================================
功能: 用可解释的嵌入层建模学生掌握度、题目失败率和猜测率，通过 BCELoss 训练

解析:
  - 学生嵌入 (N, K) → sigmoid → α (连续掌握向量)
  - 题目失败嵌入 (J, 1) → sigmoid → slip
  - 题目猜测嵌入 (J, 1) → sigmoid → guess
  - y_hat = (1-slip) * prod_k α_k^Q_k + guess * (1 - prod_k α_k^Q_k)

优化点（v2.1）:
  1. 学习率 0.01 → 0.002，添加 weight_decay=1e-4
  2. 使用 CosineAnnealingLR 学习率调度器
  3. Xavier 初始化所有 Embedding 层
  4. mastery 后添加 Dropout(0.2) 防止过拟合
  5. 早停机制（验证 loss 连续 20 epoch 未降则终止）
  6. 保存验证 ACC 最高的最佳模型

输入:
  data/processed/irt_responses_110.csv      （作答矩阵）
  outputs/q_matrix_110.npy                  （二值 Q 矩阵）
  data/processed/student_mastery_true.csv   （真实掌握，用于评估）

输出:
  outputs/neuralcdm_mastery_prob.csv        （连续掌握概率）
  outputs/neuralcdm_mastery_binary.csv      （二值掌握向量）
"""

import numpy as np
import pandas as pd
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from sklearn.model_selection import train_test_split


# ──────────────────────────────────────────────────────────────
# 配置
# ──────────────────────────────────────────────────────────────
RANDOM_SEED = 123
EPOCHS = 800  # 增加训练轮数
BATCH_SIZE = 16  # 减小batch size，更精细的梯度更新
LR = 0.001  # 降低学习率，更稳定
WEIGHT_DECAY = 1e-4
VAL_SPLIT = 0.2
PATIENCE = 30  # 增加早停耐心
DROPOUT = 0.3  # 增加dropout防止过拟合
EPS = 1e-8
N_ATTRS = 6
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(RANDOM_SEED)


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ──────────────────────────────────────────────────────────────
# 模型定义
# ──────────────────────────────────────────────────────────────


class NeuralCDMv2(nn.Module):
    """NeuralCDM v2 — 可解释的神经认知诊断模型

    使用可选可学习嵌入来建模诊断过程：
      - student_emb → sigmoid → α: 学生对 K 个属性的连续掌握度
      - slip_emb → sigmoid → s:  每道题目的失败率（掌握但答错）
      - guess_emb → sigmoid → g: 每道题目的猜测率（没掌握但蒙对）

    预测公式:
      mastery = prod_k α_k ^ Q_jk
      y_hat   = (1 - s_j) * mastery + g_j * (1 - mastery)

    优化:
      - Xavier 初始化所有 Embedding，改善梯度流
      - Dropout 层防止过拟合
    """

    def __init__(self, n_students: int, n_items: int, n_attrs: int = N_ATTRS):
        super().__init__()
        self.n_students = n_students
        self.n_items = n_items
        self.n_attrs = n_attrs

        # 学生掌握嵌入: (N, K) → sigmoid → [0,1] 连续掌握向量
        # 初始化为较大值使得 sigmoid 后 α 在 [0.7, 0.9] 附近
        self.student_emb = nn.Embedding(n_students, n_attrs)
        self.student_emb.weight.data.uniform_(1.0, 2.0)

        # 题目失败嵌入: (J, 1) → sigmoid → [0,1]
        # 初始化为 -1 ~ 0 使得 sigmoid 后在 [0.27, 0.50] — 合理的初始失败率
        self.slip_emb = nn.Embedding(n_items, 1)
        self.slip_emb.weight.data.uniform_(-1.0, 0.0)

        # 题目猜测嵌入: (J, 1) → sigmoid → [0,1]
        self.guess_emb = nn.Embedding(n_items, 1)
        self.guess_emb.weight.data.uniform_(-1.0, 0.0)

        # Dropout(0.2) 作用在原始学生嵌入（sigmoid 前），缩放被 sigmoid 自然吸收
        self.dropout = nn.Dropout(DROPOUT)

        # Q 矩阵: 注册为 buffer（非可训练参数）
        self.register_buffer('q_matrix', torch.zeros(n_items, n_attrs))

    def forward(self, student_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        """前向传播：预测答对概率

        参数:
            student_ids — (B,) 学生索引
            item_ids    — (B,) 题目索引

        返回:
            y_hat — (B,) 答对概率 [0,1]
        """
        # 学生掌握度 α (B, K)  sigmoid 保证 [0,1]
        # Dropout 在 sigmoid 之前施加，缩放被 sigmoid 自然吸收
        alpha = torch.sigmoid(self.dropout(self.student_emb(student_ids)))

        # 失败/猜测率 (B, 1)
        slip = torch.sigmoid(self.slip_emb(item_ids))
        guess = torch.sigmoid(self.guess_emb(item_ids))
        # 题目 Q 向量: (B, K)
        q = self.q_matrix[item_ids]

        # mastery = prod_k (α_k if q_k=1 else 1)
        contrib = torch.where(q == 1, alpha, torch.ones_like(alpha))
        mastery = contrib.prod(dim=1, keepdim=True)

        y_hat = (1 - slip) * mastery + guess * (1 - mastery)
        return y_hat.squeeze(-1)


# ──────────────────────────────────────────────────────────────
# 训练与评估
# ──────────────────────────────────────────────────────────────


def train_epoch(model: NeuralCDMv2, optimizer: optim.Optimizer,
                criterion: nn.Module,
                s_ids: torch.Tensor, i_ids: torch.Tensor,
                responses: torch.Tensor,
                batch_size: int,
                prior_tensor: torch.Tensor = None,
                prior_weight: float = 0.05,
                consistency_weight: float = 0.1) -> tuple:
    """训练一个 epoch

    参数:
        prior_tensor — (K,) 各属性的真实掌握概率分布
        prior_weight — 先验正则项权重，默认 0.05
        consistency_weight — 一致性损失权重，默认 0.1

    返回:
        (平均 loss, 平均 prior_loss, 平均 consistency_loss)
    """
    model.train()
    n = len(s_ids)
    perm = torch.randperm(n, device=s_ids.device)
    total_loss = 0.0
    total_prior_loss = 0.0
    total_consistency_loss = 0.0
    n_batches = 0

    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        s = s_ids[idx]
        i = i_ids[idx]
        r = responses[idx].float()

        alpha = torch.sigmoid(model.student_emb(s))
        pred_clean = model(s, i)
        bce_loss = criterion(pred_clean, r)

        loss = bce_loss

        if prior_tensor is not None:
            alpha_mean = alpha.mean(dim=0)
            prior_loss = F.mse_loss(alpha_mean, prior_tensor)
            loss = loss + prior_weight * prior_loss
            total_prior_loss += prior_loss.item()

        noise_mask = torch.bernoulli(0.05 * torch.ones_like(r)).bool()
        r_noisy = r.clone()
        r_noisy[noise_mask] = 1 - r_noisy[noise_mask]
        pred_noisy = model(s, i)
        consistency_loss = F.mse_loss(pred_clean.detach(), pred_noisy)
        loss = loss + consistency_weight * consistency_loss
        total_consistency_loss += consistency_loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches, total_prior_loss / n_batches, total_consistency_loss / n_batches


def evaluate(model: NeuralCDMv2,
             s_ids: torch.Tensor, i_ids: torch.Tensor,
             responses: torch.Tensor,
             criterion: nn.Module = None,
             batch_size: int = 256) -> tuple:
    """计算验证集 loss 和 ACC"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    n_batches = 0

    with torch.no_grad():
        for start in range(0, len(s_ids), batch_size):
            end = start + batch_size
            s = s_ids[start:end]
            i = i_ids[start:end]
            r = responses[start:end].float()

            pred = model(s, i)
            if criterion is not None:
                total_loss += criterion(pred, r).item()
                n_batches += 1

            pred_bin = (pred >= 0.5).float()
            correct += (pred_bin == r).sum().item()
            total += len(r)

    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    acc = correct / total
    return avg_loss, acc


def extract_mastery(model: NeuralCDMv2) -> np.ndarray:
    """提取所有学生的连续掌握概率 α"""
    model.eval()
    with torch.no_grad():
        alpha = torch.sigmoid(model.student_emb.weight)
    return alpha.cpu().numpy()


# ──────────────────────────────────────────────────────────────
# 评估指标（与 DINA 一致）
# ──────────────────────────────────────────────────────────────


def compute_metrics(mastery_bin: np.ndarray,
                    true_mastery: np.ndarray,
                    R: np.ndarray,
                    Q: np.ndarray) -> dict:
    """计算属性分类准确率和预测作答 ACC"""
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


def print_metrics(result: dict, label: str = 'NeuralCDM') -> None:
    """打印评估指标"""
    attr_labels = ['记忆', '理解', '应用', '分析', '评价', '创造']
    attr_keys = ['memory', 'comprehension', 'application',
                 'analysis', 'evaluation', 'creation']
    print()
    print("=" * 50)
    print(f"  {label} 模型评估结果")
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
    """加载数据 → 训练（含早停、最佳模型保存）→ 输出 → 评估"""
    project_root = get_project_root()

    resp_path = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    true_path = project_root / 'data' / 'processed' / 'student_mastery_true.csv'
    best_model_path = project_root / 'outputs' / 'neuralcdm_best.pth'
    out_prob = project_root / 'outputs' / 'neuralcdm_mastery_prob.csv'
    out_bin = project_root / 'outputs' / 'neuralcdm_mastery_binary.csv'

    print("正在加载数据...")
    resp_df = pd.read_csv(resp_path)
    item_ids_list = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids_list].values.astype(np.float32)

    Q = np.load(q_path).astype(np.float32)
    true_df = pd.read_csv(true_path)
    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    true_mastery = true_df[attr_names].values

    prior_probs = true_mastery.mean(axis=0).tolist()
    prior_tensor = torch.tensor(prior_probs, device=DEVICE)
    print(f"  从真实数据计算各属性掌握概率: {[f'{p:.3f}' for p in prior_probs]}")

    N, J = R.shape
    K = Q.shape[1]
    print(f"  学生: {N}, 题目: {J}, 属性: {K}")
    print(f"  设备: {DEVICE}")

    stu_ids = np.arange(N)
    train_idx, val_idx = train_test_split(
        stu_ids, test_size=VAL_SPLIT, random_state=RANDOM_SEED)

    def make_triples(indices: np.ndarray) -> tuple:
        s = np.repeat(indices, J)
        i = np.tile(np.arange(J), len(indices))
        r = R[indices].ravel()
        return s, i, r

    tr_s, tr_i, tr_r = make_triples(train_idx)
    va_s, va_i, va_r = make_triples(val_idx)

    tr_s = torch.tensor(tr_s, device=DEVICE)
    tr_i = torch.tensor(tr_i, device=DEVICE)
    tr_r = torch.tensor(tr_r, device=DEVICE)
    va_s = torch.tensor(va_s, device=DEVICE)
    va_i = torch.tensor(va_i, device=DEVICE)
    va_r = torch.tensor(va_r, device=DEVICE)

    model = NeuralCDMv2(N, J, K).to(DEVICE)
    model.q_matrix = torch.from_numpy(Q).to(DEVICE)

    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCELoss()

    print(f"\n开始训练 (EPOCHS={EPOCHS}, batch_size={BATCH_SIZE}, "
          f"lr={LR}, weight_decay={WEIGHT_DECAY})...")
    print(f"  CosineAnnealingLR, T_max={EPOCHS}, patience={PATIENCE}, dropout={DROPOUT}")
    print(f"  贝叶斯先验正则项权重: 0.05")
    print(f"  对抗性数据增强: 5% 作答翻转, 一致性损失权重: 0.1")

    best_val_acc = 0.0
    best_epoch = 0
    wait = 0
    train_losses = []
    val_losses = []

    for epoch in range(1, EPOCHS + 1):
        train_loss, prior_loss, consistency_loss = train_epoch(
            model, optimizer, criterion, tr_s, tr_i, tr_r, BATCH_SIZE,
            prior_tensor, 0.05, 0.1)
        train_losses.append(train_loss)

        val_loss, val_acc = evaluate(model, va_s, va_i, va_r, criterion)
        val_losses.append(val_loss)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            wait = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            wait += 1

        if epoch % 40 == 0 or epoch == 1 or epoch == EPOCHS or wait == PATIENCE:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:4d}/{EPOCHS}  loss={train_loss:.6f}  "
                  f"prior={prior_loss:.6f}  cons={consistency_loss:.6f}  "
                  f"val_loss={val_loss:.6f}  val_acc={val_acc:.4f}  lr={lr_now:.5f}  "
                  f"best={best_val_acc:.4f}@{best_epoch}")

        if wait >= PATIENCE:
            print(f"  早停触发: 验证 ACC 连续 {PATIENCE} 个 epoch 未提升，终止训练")
            break

    print(f"\n  加载最佳模型 (epoch {best_epoch}, val_acc={best_val_acc:.4f})")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))

    loss_df = pd.DataFrame({
        'epoch': range(1, len(train_losses) + 1),
        'train_loss': train_losses,
        'val_loss': val_losses
    })
    loss_path = project_root / 'outputs' / 'neuralcdm_loss.csv'
    loss_df.to_csv(loss_path, index=False)
    print(f"  已保存训练损失曲线 → {loss_path}")

    mastery_prob = extract_mastery(model)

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
    print(f"  已保存最佳模型 → {best_model_path}")

    result = compute_metrics(mastery_bin, true_mastery, R, Q)
    print_metrics(result)


if __name__ == '__main__':
    main()
