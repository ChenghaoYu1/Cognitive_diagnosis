"""
鍏钩瀵规瘮瀹為獙锛氭墍鏈夋ā鍨嬩娇鐢ㄧ浉鍚岃缁冨鐢熸暟
==========================================
鍙戠幇: NeuralCDM 绯荤敤 80/20 鍒掑垎鍋氭棭鍋滐紙80浜鸿缁冿級锛?       鑰?DINA/wDINA 鐨?EM 浣跨敤鍏ㄩ儴 100 浜恒€?       鏈剼鏈帶鍒舵墍鏈夋ā鍨嬩娇鐢ㄧ浉鍚岀殑 80 浜鸿缁冮泦銆?
璁捐:
  - 80 鍚嶅鐢燂紙鍓?80 浜猴級浣滀负鎵€鏈夋ā鍨嬬殑璁粌鏁版嵁
  - DINA/wDINA: EM 鍦?80 浜轰笂璁粌
  - NeuralCDM/Conf-NeuralCDM: 鍦ㄥ悓鏍风殑 80 浜轰腑 64/16 鍒掑垎鍋氭棭鍋?  - 璇勪及: 瀵规瘮妯″瀷瀵硅缁?80 浜虹殑鎺屾彙浼拌 vs 鐪熷疄鎺屾彙
  - 杈撳嚭鍒?outputs/fair_benchmark/
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cdm.dina import em_train
from cdm.wdina import em_train_weighted
from cdm.gdina import em_train_gdina
from cdm.neural_cdm import NeuralCDMv2, train_epoch, evaluate as ncdm_evaluate, extract_mastery
from cdm.conf_neural_cdm import ConfNeuralCDM

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
ATTR_LABELS = ['璁板繂', '鐞嗚В', '搴旂敤', '鍒嗘瀽', '璇勪环', '鍒涢€?]
MODEL_NAMES = ['DINA', 'G-DINA', 'wDINA', 'NeuralCDM', 'Conf-NeuralCDM']
N_TRAIN = 80
RANDOM_SEED = 42
DEVICE = torch.device('cpu')

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# 鈹€鈹€ 鏁版嵁鍔犺浇 鈹€鈹€

def load_data():
    resp_df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in resp_df.columns if c != 'student_id']
    R = resp_df[item_ids].values.astype(np.float32)
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)
    true_mastery = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_mastery_true.csv')[ATTR_NAMES].values
    return R, Q, Q_soft, true_mastery


def make_triples(R_mat, indices, J):
    s = np.repeat(indices, J)
    i = np.tile(np.arange(J), len(indices))
    r = R_mat[indices].ravel().astype(np.float32)
    return s, i, r


# 鈹€鈹€ 璁粌鍑芥暟 鈹€鈹€

def train_neuralcdm(R_train, Q, n_students, J, K):
    """璁粌 NeuralCDM锛?0/20 鍐呴儴鍒掑垎鍋氭棭鍋滐級"""
    stu_ids = np.arange(n_students)
    train_idx, val_idx = train_test_split(stu_ids, test_size=0.2, random_state=RANDOM_SEED)

    tr_s, tr_i, tr_r = make_triples(R_train, train_idx, J)
    va_s, va_i, va_r = make_triples(R_train, val_idx, J)

    tr_s = torch.tensor(tr_s, device=DEVICE)
    tr_i = torch.tensor(tr_i, device=DEVICE)
    tr_r = torch.tensor(tr_r, device=DEVICE)
    va_s = torch.tensor(va_s, device=DEVICE)
    va_i = torch.tensor(va_i, device=DEVICE)
    va_r = torch.tensor(va_r, device=DEVICE)

    model = NeuralCDMv2(n_students, J, K).to(DEVICE)
    model.q_matrix = torch.from_numpy(Q).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.002, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)
    criterion = nn.BCELoss()

    best_val_acc = 0.0
    best_state = None
    wait = 0

    for epoch in range(1, 501):
        loss = train_epoch(model, optimizer, criterion, tr_s, tr_i, tr_r, 32)
        val_loss, val_acc = ncdm_evaluate(model, va_s, va_i, va_r, criterion)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            wait = 0
            best_state = model.state_dict().copy()
        else:
            wait += 1
        if wait >= 20:
            break

    model.load_state_dict(best_state)
    return extract_mastery(model)


def train_conf_neuralcdm(R_train, Q_soft, n_students, J, K):
    """璁粌 Conf-NeuralCDM锛?0/20 鍐呴儴鍒掑垎鍋氭棭鍋滐級"""
    stu_ids = np.arange(n_students)
    train_idx, val_idx = train_test_split(stu_ids, test_size=0.2, random_state=RANDOM_SEED)

    tr_s, tr_i, tr_r = make_triples(R_train, train_idx, J)
    va_s, va_i, va_r = make_triples(R_train, val_idx, J)

    tr_s = torch.tensor(tr_s, device=DEVICE)
    tr_i = torch.tensor(tr_i, device=DEVICE)
    tr_r = torch.tensor(tr_r, device=DEVICE)
    va_s = torch.tensor(va_s, device=DEVICE)
    va_i = torch.tensor(va_i, device=DEVICE)
    va_r = torch.tensor(va_r, device=DEVICE)

    model = ConfNeuralCDM(n_students, J, K).to(DEVICE)
    model.soft_matrix = torch.from_numpy(Q_soft).to(DEVICE)

    optimizer = optim.Adam([
        {'params': model.student_emb.parameters(), 'lr': 0.05},
        {'params': model.slip_emb.parameters(), 'lr': 0.01},
        {'params': model.guess_emb.parameters(), 'lr': 0.01},
    ], weight_decay=0.0)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    criterion = nn.BCELoss()

    best_val_acc = 0.0
    best_state = None
    wait = 0

    for epoch in range(1, 101):
        model.train()
        perm = torch.randperm(len(tr_s), device=DEVICE)
        for start in range(0, len(tr_s), 32):
            idx = perm[start:start + 32]
            pred, _ = model(tr_s[idx], tr_i[idx])
            loss = criterion(pred, tr_r[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for start in range(0, len(va_s), 256):
                end = start + 256
                pred, _ = model(va_s[start:end], va_i[start:end])
                correct += ((pred >= 0.5).float() == va_r[start:end]).sum().item()
                total += len(va_r[start:end])
        val_acc = correct / total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            wait = 0
            best_state = model.state_dict().copy()
        else:
            wait += 1
        if wait >= 20:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        alpha = torch.sigmoid(model.student_emb.weight)
    return alpha.cpu().numpy()


# 鈹€鈹€ 璇勪及 鈹€鈹€

def compute_metrics(mastery_prob, true_mastery, R, Q):
    mastery_bin = (mastery_prob >= 0.5).astype(int)
    acc_per_attr = (mastery_bin == true_mastery).mean(axis=0)
    avg_attr_acc = float(acc_per_attr.mean())

    q_bool = Q.astype(bool)
    mastered_bool = mastery_bin[:, None, :].astype(bool)
    eta = (~q_bool[None, :, :] | mastered_bool).all(axis=2).astype(int)
    pred_acc = float((eta == R).mean())

    rmse = float(np.sqrt(((mastery_prob - true_mastery) ** 2).mean()))

    auc_per_attr = np.zeros(mastery_prob.shape[1])
    for k in range(mastery_prob.shape[1]):
        if len(np.unique(true_mastery[:, k])) == 2:
            auc_per_attr[k] = roc_auc_score(true_mastery[:, k], mastery_prob[:, k])
        else:
            auc_per_attr[k] = float('nan')
    avg_auc = float(np.nanmean(auc_per_attr))

    return {'attr_acc': acc_per_attr, 'avg_attr_acc': avg_attr_acc,
            'pred_acc': pred_acc, 'rmse': rmse, 'avg_auc': avg_auc}


# 鈹€鈹€ 涓绘祦绋?鈹€鈹€

def main():
    print("=" * 60)
    print("  鍏钩瀵规瘮瀹為獙锛堟墍鏈夋ā鍨嬩娇鐢ㄧ浉鍚?80 浜鸿缁冿級")
    print("=" * 60)

    R, Q, Q_soft, true_mastery = load_data()
    J, K = Q.shape
    train_stu = np.arange(N_TRAIN)
    print(f"\n  璁粌浜烘暟: {N_TRAIN}, 璇勪及浜烘暟: {N_TRAIN}")
    print(f"  棰樼洰鏁? {J}, 灞炴€ф暟: {K}")

    results = {}

    # DINA: EM 鍦?80 浜轰笂璁粌
    print("\n  璁粌 DINA ...")
    _, _, _, mastery_dina = em_train(R[train_stu], Q, K)
    results['DINA'] = compute_metrics(mastery_dina, true_mastery[train_stu], R[train_stu], Q)
    print(f"    avg_attr={results['DINA']['avg_attr_acc']:.4f}  pred_acc={results['DINA']['pred_acc']:.4f}")

    # G-DINA: EM 鍦?80 浜轰笂璁粌
    print("\n  璁粌 G-DINA ...")
    _, _, _, mastery_gdina = em_train_gdina(R[train_stu], Q, K)
    results['G-DINA'] = compute_metrics(mastery_gdina, true_mastery[train_stu], R[train_stu], Q)
    print(f"    avg_attr={results['G-DINA']['avg_attr_acc']:.4f}  pred_acc={results['G-DINA']['pred_acc']:.4f}")

    # wDINA: EM 鍦?80 浜轰笂璁粌
    print("\n  璁粌 wDINA ...")
    _, _, _, mastery_wdina = em_train_weighted(R[train_stu], Q, Q_soft, K)
    results['wDINA'] = compute_metrics(mastery_wdina, true_mastery[train_stu], R[train_stu], Q)
    print(f"    avg_attr={results['wDINA']['avg_attr_acc']:.4f}  pred_acc={results['wDINA']['pred_acc']:.4f}")

    # NeuralCDM: 80/20 鍒掑垎鏃╁仠
    print("\n  璁粌 NeuralCDM ...")
    mastery_ncdm = train_neuralcdm(R[train_stu], Q, N_TRAIN, J, K)
    results['NeuralCDM'] = compute_metrics(mastery_ncdm, true_mastery[train_stu], R[train_stu], Q)
    print(f"    avg_attr={results['NeuralCDM']['avg_attr_acc']:.4f}  pred_acc={results['NeuralCDM']['pred_acc']:.4f}")

    # Conf-NeuralCDM: 80/20 鍒掑垎鏃╁仠
    print("\n  璁粌 Conf-NeuralCDM ...")
    mastery_conf = train_conf_neuralcdm(R[train_stu], Q_soft, N_TRAIN, J, K)
    results['Conf-NeuralCDM'] = compute_metrics(mastery_conf, true_mastery[train_stu], R[train_stu], Q)
    print(f"    avg_attr={results['Conf-NeuralCDM']['avg_attr_acc']:.4f}  pred_acc={results['Conf-NeuralCDM']['pred_acc']:.4f}")

    # 鈹€鈹€ 杈撳嚭瀵规瘮琛?鈹€鈹€
    out_dir = PROJECT_ROOT / 'outputs' / 'fair_benchmark'
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for name in MODEL_NAMES:
        m = results[name]
        row = {'妯″瀷': name}
        for attr_name, val in zip(ATTR_NAMES, m['attr_acc']):
            row[attr_name] = round(val, 4)
        row['骞冲潎灞炴€?] = round(m['avg_attr_acc'], 4)
        row['棰勬祴ACC'] = round(m['pred_acc'], 4)
        row['AUC'] = round(m['avg_auc'], 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = out_dir / 'fair_comparison.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8')

    # 鎺у埗鍙版墦鍗?    print(f"\n{'=' * 80}")
    print(f"  鍏钩瀵规瘮缁撴灉锛堣缁冧汉鏁?{N_TRAIN}锛?)
    print(f"{'=' * 80}")
    header = f"{'鎸囨爣':<12s}"
    for m in MODEL_NAMES:
        header += f"  {m:<14s}"
    print(header)
    print("-" * 80)

    for label, key in zip(ATTR_LABELS + ['骞冲潎灞炴€?, '棰勬祴ACC', 'AUC'],
                          ATTR_NAMES + ['骞冲潎灞炴€?, '棰勬祴ACC', 'AUC']):
        row_str = f"{label:<12s}"
        for name in MODEL_NAMES:
            entry = df[df['妯″瀷'] == name]
            val = entry[key].iloc[0]
            row_str += f"  {val:<14.4f}"
        print(row_str)
    print("=" * 80)

    print(f"\n  宸蹭繚瀛?鈫?{csv_path}")
    print("鍏钩瀵规瘮瀹為獙瀹屾垚")


if __name__ == '__main__':
    main()

