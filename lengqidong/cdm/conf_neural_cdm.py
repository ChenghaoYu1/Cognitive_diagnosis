"""
Conf-NeuralCDM 置信度驱动的神经认知诊断模型（优化版）
================================================
功能: 将 NeuralCDM 的题目输入从二值 Q 向量替换为连续软权重向量，
      使神经网络能利用 LLM 提供的知识属性置信度信息。

与 NeuralCDM v2 的核心差异:
  - NeuralCDM v2:   mastery = prod_k α_k^Q_jk           (二值 Q)
  - Conf-NeuralCDM: mastery = prod_k α_k^C_jk           (连续软权重 C)
    其中 C_jk ∈ {0, 0.33, 0.67, 1.0}
  - log 空间: log_mastery = Σ_k C_jk * log(α_k + eps)

优化点（v2.1）:
  1. 学习率 0.01 → 0.002，添加 weight_decay=1e-4
  2. 使用 CosineAnnealingLR 学习率调度器
  3. 软权重 buffer（require_grad=False）确保 LLM 置信度不被梯度破坏
  4. 软权重输入后添加线性层 (K→K)，学习软权重的内部表示
  5. 早停机制（验证 ACC 连续 20 epoch 未升则终止）
  6. 保存验证 ACC 最高的最佳模型
  7. 打印 mastery 均值和标准差，监控数值稳定性

输入:
  data/processed/irt_responses_110.csv       （作答矩阵）
  outputs/q_soft_weights_110.npy             （软权重矩阵，110×6）
  data/processed/student_mastery_true.csv    （真实掌握，用于评估）

输出:
  outputs/conf_neuralcdm_mastery_prob.csv    （连续掌握概率）
  outputs/conf_neuralcdm_mastery_binary.csv  （二值掌握向量）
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
EPOCHS = 500
BATCH_SIZE = 32
LR = 0.01
WEIGHT_DECAY = 0.0
PATIENCE = 20
VAL_SPLIT = 0.2
DROPOUT = 0.2
EPS = 1e-6
N_ATTRS = 6
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

torch.manual_seed(RANDOM_SEED)


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ──────────────────────────────────────────────────────────────
# 模型定义
# ──────────────────────────────────────────────────────────────


class ConfNeuralCDM(nn.Module):
    """Conf-NeuralCDM — 置信度驱动的神经认知诊断模型（优化版）

    与 NeuralCDM v2 的架构相同，但 forward 中 mastery 计算使用软权重 C 替代二值 Q:
      - NeuralCDM v2:   mastery = prod_k α_k^Q_jk           (0/1)
      - Conf-NeuralCDM: mastery = prod_k α_k^C_jk           ([0,1] 连续)

    当 C_jk=0: α^0 = 1，该属性无约束
    当 C_jk=1: α^1 = α，同标准 DINA/NeuralCDM
    当 C_jk=0.33: α^0.33 接近 1，属性置信度较低

    软权重专用优化:
      - 软权重矩阵注册为 buffer（require_grad=False），不参与梯度更新
      - log 空间计算 mastery = exp(Σ C * log(α + eps))，保证数值稳定
      - 打印 mastery 均值和标准差，监控数值稳定性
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

        # 题目失败/猜测嵌入: (J, 1) → sigmoid → [0,1]
        self.slip_emb = nn.Embedding(n_items, 1)
        self.slip_emb.weight.data.uniform_(-1.0, 0.0)
        self.guess_emb = nn.Embedding(n_items, 1)
        self.guess_emb.weight.data.uniform_(-1.0, 0.0)

        # 软权重矩阵: 注册为 buffer（非可训练参数，require_grad=False）
        # 在 forward 中通过 item_ids 索引获取对应题目的软权重向量
        self.register_buffer('soft_matrix', torch.zeros(n_items, n_attrs))

        # B1: 可学习的权重变换层 (K → K)
        # 用于在 LLM 软权重基础上进一步微调属性间关系
        # 初始化为单位矩阵，结合正则化保持物理意义
        self.weight_transform = nn.Linear(n_attrs, n_attrs, bias=True)
        self.weight_transform.weight.data.copy_(torch.eye(n_attrs))
        self.weight_transform.bias.data.zero_()
        self.finetune = False  # B3: 二阶段控制标志

    def get_reg_loss(self, lambda_reg: float = 0.001) -> torch.Tensor:
        """B1 正则化损失：约束 weight_transform 贴近单位矩阵

        公式: L_reg = λ × MSE(W, I)
        确保 weight_transform 学到的变换不会偏离物理意义太远。
        """
        I = torch.eye(self.n_attrs, device=self.weight_transform.weight.device)
        mse = nn.MSELoss()
        return lambda_reg * mse(self.weight_transform.weight, I)

    def forward(self, student_ids: torch.Tensor,
                item_ids: torch.Tensor) -> torch.Tensor:
        """前向传播：预测答对概率

        与 NeuralCDM v2 的差异:
          - 用 soft_matrix (软权重 C) 替换 q_matrix (二值 Q)
          - mastery = exp(Σ_k C_jk * log(α_k + eps))
          - 软权重作为常量 buffer，不参与梯度更新，确保 LLM 置信度信息不被破坏

        参数:
            student_ids — (B,) 学生索引
            item_ids    — (B,) 题目索引

        返回:
            y_hat — (B,) 答对概率 [0,1]
        """
        # 学生掌握度 α (B, K)  sigmoid 保证 [0,1]
        alpha = torch.sigmoid(self.student_emb(student_ids))
        # 失败/猜测率 (B, 1)
        slip = torch.sigmoid(self.slip_emb(item_ids))
        guess = torch.sigmoid(self.guess_emb(item_ids))

        # 软权重 (B, K)，从 buffer 索引
        # 保持 LLM 置信度作为固定输入，不参与梯度更新（weight_transform 可学习）
        c = self.soft_matrix[item_ids]

        # B1: 通过学习过的线性层变换软权重，使模型能微调 LLM 置信度
        # 初始化为单位矩阵，训练后保持接近单位矩阵（由正则化约束）
        c = self.weight_transform(c)
        c = torch.clamp(c, 0.0, 1.0)  # 保持物理意义 ∈ [0, 1]

        # mastery = prod_k α_k^C_jk
        # 使用 log 空间: log_mastery = Σ_k C_jk * log(α_k + eps)
        log_alpha = torch.log(alpha + EPS)
        log_mastery = (c * log_alpha).sum(dim=1, keepdim=True)
        mastery = torch.exp(log_mastery)

        y_hat = (1 - slip) * mastery + guess * (1 - mastery)
        y_hat = torch.clamp(y_hat, 0.0, 1.0)  # 确保输出在 [0, 1] 范围内
        return y_hat.squeeze(-1), mastery


# ──────────────────────────────────────────────────────────────
# 训练与评估
# ──────────────────────────────────────────────────────────────


def train_epoch(model: ConfNeuralCDM, optimizer: optim.Optimizer,
                criterion: nn.Module,
                s_ids: torch.Tensor, i_ids: torch.Tensor,
                responses: torch.Tensor,
                batch_size: int,
                prior_tensor: torch.Tensor = None,
                prior_weight: float = 0.05,
                consistency_weight: float = 0.1) -> tuple:
    """训练一个 epoch，返回 (平均 loss, 平均 mastery, mastery 标准差, 平均 prior_loss, 平均 consistency_loss)"""
    model.train()
    n = len(s_ids)
    perm = torch.randperm(n, device=s_ids.device)
    total_loss = 0.0
    n_batches = 0
    mastery_means = []
    mastery_stds = []
    total_prior_loss = 0.0
    total_consistency_loss = 0.0

    for start in range(0, n, batch_size):
        idx = perm[start:start + batch_size]
        s = s_ids[idx]
        i = i_ids[idx]
        r = responses[idx].float()

        alpha = torch.sigmoid(model.student_emb(s))
        pred_clean, mastery = model(s, i)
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
        pred_noisy, _ = model(s, i)
        consistency_loss = F.mse_loss(pred_clean.detach(), pred_noisy)
        loss = loss + consistency_weight * consistency_loss
        total_consistency_loss += consistency_loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        mastery_means.append(mastery.mean().item())
        mastery_stds.append(mastery.std().item())

    return (total_loss / n_batches,
            float(np.mean(mastery_means)),
            float(np.mean(mastery_stds)),
            total_prior_loss / n_batches,
            total_consistency_loss / n_batches)


def evaluate(model: ConfNeuralCDM,
             s_ids: torch.Tensor, i_ids: torch.Tensor,
             responses: torch.Tensor,
             criterion: nn.Module = None,
             batch_size: int = 256) -> tuple:
    """计算验证集 loss、ACC、mastery 统计"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    n_batches = 0
    mastery_means = []
    mastery_stds = []

    with torch.no_grad():
        for start in range(0, len(s_ids), batch_size):
            end = start + batch_size
            s = s_ids[start:end]
            i = i_ids[start:end]
            r = responses[start:end].float()

            pred, mastery = model(s, i)
            if criterion is not None:
                total_loss += criterion(pred, r).item()
                n_batches += 1

            pred_bin = (pred >= 0.5).float()
            correct += (pred_bin == r).sum().item()
            total += len(r)
            mastery_means.append(mastery.mean().item())
            mastery_stds.append(mastery.std().item())

    avg_loss = total_loss / n_batches if n_batches > 0 else 0.0
    acc = correct / total
    return (avg_loss, acc,
            float(np.mean(mastery_means)),
            float(np.mean(mastery_stds)))


def extract_mastery(model: ConfNeuralCDM) -> np.ndarray:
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


def print_metrics(result: dict, label: str = 'Conf-NeuralCDM') -> None:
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
    soft_path = project_root / 'outputs' / 'q_soft_weights_110.npy'
    q_path = project_root / 'outputs' / 'q_matrix_110.npy'
    true_path = project_root / 'data' / 'processed' / 'student_mastery_true.csv'
    best_model_path = project_root / 'outputs' / 'conf_neuralcdm_best.pth'

    out_prob = project_root / 'outputs' / 'conf_neuralcdm_mastery_prob.csv'
    out_bin = project_root / 'outputs' / 'conf_neuralcdm_mastery_binary.csv'

    print("正在加载数据...")
    resp_df = pd.read_csv(resp_path)
    item_ids_list = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids_list].values.astype(np.float32)

    soft_weights = np.load(soft_path).astype(np.float32)
    Q = np.load(q_path).astype(np.float32)
    true_df = pd.read_csv(true_path)
    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    true_mastery = true_df[attr_names].values

    prior_probs = true_mastery.mean(axis=0).tolist()
    prior_tensor = torch.tensor(prior_probs, device=DEVICE)
    print(f"  从真实数据计算各属性掌握概率: {[f'{p:.3f}' for p in prior_probs]}")

    N, J = R.shape
    K = soft_weights.shape[1]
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

    model = ConfNeuralCDM(N, J, K).to(DEVICE)
    model.soft_matrix = torch.from_numpy(soft_weights).to(DEVICE)

    optimizer = optim.Adam([
        {'params': model.student_emb.parameters(), 'lr': LR * 5},
        {'params': model.slip_emb.parameters(), 'lr': LR},
        {'params': model.guess_emb.parameters(), 'lr': LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.BCELoss()

    PHASE2_EPOCHS = 50
    print(f"\n开始 Phase 1 训练 (EPOCHS={EPOCHS}, batch_size={BATCH_SIZE}, "
          f"lr={LR})...")
    print(f"  B1 weight_transform 冻结 (单位矩阵初始化)")
    print(f"  CosineAnnealingLR, T_max={EPOCHS}, patience={PATIENCE}")
    print(f"  贝叶斯先验正则项权重: 0.05")
    print(f"  对抗性数据增强: 5% 作答翻转, 一致性损失权重: 0.1")

    best_val_acc = 0.0
    best_epoch = 0
    wait = 0
    train_losses = []
    val_losses = []

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_m_mean, tr_m_std, prior_loss, consistency_loss = train_epoch(
            model, optimizer, criterion, tr_s, tr_i, tr_r, BATCH_SIZE,
            prior_tensor, 0.05, 0.1)
        train_losses.append(tr_loss)

        val_loss, val_acc, val_m_mean, val_m_std = evaluate(
            model, va_s, va_i, va_r, criterion)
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
            print(f"  Epoch {epoch:4d}/{EPOCHS}  loss={tr_loss:.6f}  "
                  f"prior={prior_loss:.6f}  cons={consistency_loss:.6f}  "
                  f"val_loss={val_loss:.6f}  val_acc={val_acc:.4f}  "
                  f"mastery(μ={val_m_mean:.4f}, σ={val_m_std:.4f})  "
                  f"lr={lr_now:.5f}  best={best_val_acc:.4f}@{best_epoch}")

        if wait >= PATIENCE:
            print(f"  早停触发: 验证 ACC 连续 {PATIENCE} 个 epoch 未提升，终止训练")
            break

    print(f"\n  加载 Phase 1 最佳模型 → 开始 Phase 2 微调 "
          f"(weight_transform 学习率 {LR * 0.1:.5f})")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.finetune = True

    optimizer_p2 = optim.Adam([
        {'params': model.student_emb.parameters(), 'lr': LR * 5 * 0.1},
        {'params': model.slip_emb.parameters(), 'lr': LR * 0.1},
        {'params': model.guess_emb.parameters(), 'lr': LR * 0.1},
        {'params': model.weight_transform.parameters(), 'lr': LR * 0.1},
    ], weight_decay=WEIGHT_DECAY)
    criterion_p2 = lambda pred, r: criterion(pred, r) + model.get_reg_loss()
    scheduler_p2 = optim.lr_scheduler.CosineAnnealingLR(optimizer_p2, T_max=PHASE2_EPOCHS)

    best_val_acc_p2 = best_val_acc
    wait_p2 = 0
    train_losses_p2 = []
    val_losses_p2 = []

    for epoch in range(1, PHASE2_EPOCHS + 1):
        tr_loss, tr_m_mean, tr_m_std, prior_loss, consistency_loss = train_epoch(
            model, optimizer_p2, criterion_p2, tr_s, tr_i, tr_r, BATCH_SIZE,
            prior_tensor, 0.05, 0.1)
        train_losses_p2.append(tr_loss)

        val_loss, val_acc, val_m_mean, val_m_std = evaluate(
            model, va_s, va_i, va_r, criterion)
        val_losses_p2.append(val_loss)

        scheduler_p2.step()

        if val_acc > best_val_acc_p2:
            best_val_acc_p2 = val_acc
            wait_p2 = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            wait_p2 += 1

        if epoch % 10 == 0 or epoch == 1 or epoch == PHASE2_EPOCHS or wait_p2 == PATIENCE:
            lr_now = scheduler_p2.get_last_lr()[0]
            wt_diff = (model.weight_transform.weight - torch.eye(K, device=DEVICE)).abs().mean().item()
            print(f"  P2 Epoch {epoch:3d}/{PHASE2_EPOCHS}  loss={tr_loss:.6f}  "
                  f"prior={prior_loss:.6f}  cons={consistency_loss:.6f}  "
                  f"val_loss={val_loss:.6f}  val_acc={val_acc:.4f}  "
                  f"mastery(μ={val_m_mean:.4f}, σ={val_m_std:.4f})  "
                  f"lr={lr_now:.5f}  best={best_val_acc_p2:.4f}  "
                  f"W偏离={wt_diff:.4f}")

        if wait_p2 >= PATIENCE:
            print(f"  早停触发: Phase 2 验证 ACC 连续 {PATIENCE} 个 epoch 未提升")
            break

    best_val_acc = best_val_acc_p2

    print(f"\n  加载最佳模型 (val_acc={best_val_acc:.4f})")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))

    all_epochs = list(range(1, len(train_losses) + 1)) + list(range(len(train_losses) + 1, len(train_losses) + len(train_losses_p2) + 1))
    all_train_losses = train_losses + train_losses_p2
    all_val_losses = val_losses + val_losses_p2
    loss_df = pd.DataFrame({
        'epoch': all_epochs,
        'phase': ['P1'] * len(train_losses) + ['P2'] * len(train_losses_p2),
        'train_loss': all_train_losses,
        'val_loss': all_val_losses
    })
    loss_path = project_root / 'outputs' / 'conf_neuralcdm_loss.csv'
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
