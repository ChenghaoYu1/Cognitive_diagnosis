"""13
鑳藉姏鎰熺煡 Platt Scaling 姒傜巼鏍″噯
=================================
閫氳繃 LogisticRegression 瀛︿範鑳藉姏渚濊禆鐨勬牎鍑嗘槧灏勶紝
灏嗚瘖鏂ā鍨嬬殑棰勬祴姒傜巼鏍″噯鍒版洿鎺ヨ繎鐪熷疄浣滅瓟姒傜巼銆?
鏍稿績鎬濊矾:
  p_cal = 1 / (1 + exp(A * P_pred + B * 胃_est + C))

鍏朵腑:
  - P_pred: 妯″瀷鍘熷棰勬祴姒傜巼
  - 胃_est: 瀛︾敓鑳藉姏浠ｇ悊锛堟帉鎻℃鐜囧潎鍊硷級
  - A, B, C: 浠庢暟鎹腑瀛︿範鐨勭郴鏁?
杈撳叆:
  data/processed/irt_responses_110.csv       锛堢湡瀹炰綔绛旓級
  outputs/q_matrix_110.npy                   锛圦 鐭╅樀锛?  outputs/q_soft_weights_110.npy             锛堣蒋鏉冮噸锛?  outputs/*_mastery_prob.csv                锛堝悇妯″瀷鎺屾彙姒傜巼锛?  outputs/*_params.csv                      锛圗M 妯″瀷鍙傛暟锛?  outputs/*_best.pth                        锛堢缁忕綉缁滄ā鍨嬫潈閲嶏級
  data/processed/student_theta.csv          锛圛RT 胃锛?  data/processed/item_params.csv            锛圛RT 棰樼洰鍙傛暟锛?
杈撳嚭:
  outputs/*_pred_calibrated.csv             锛堟牎鍑嗗悗棰勬祴姒傜巼锛?  outputs/calibration_summary.csv           锛堟牎鍑嗘晥鏋滅粺璁★級
  outputs/figures/calibration_effect.png    锛堟牎鍑嗗墠鍚庡姣斿浘锛?"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from cdm.neural_cdm import NeuralCDMv2
from cdm.conf_neural_cdm import ConfNeuralCDM
from cdm.gdina import generate_all_patterns

DEVICE = torch.device('cpu')
ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']


def load_theta() -> np.ndarray:
    """鍔犺浇瀛︾敓 胃 鍚戦噺 (N, 3)"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'student_theta.csv')
    return df[['theta1', 'theta2', 'theta3']].values


def load_item_params() -> tuple:
    """鍔犺浇 IRT 棰樼洰鍙傛暟"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'item_params.csv')
    a = df[['a1', 'a2', 'a3']].values
    b = df['b'].values
    c = df['c'].values
    return a, b, c


def load_responses() -> tuple:
    """鍔犺浇浣滅瓟鐭╅樀"""
    df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    item_ids = [c for c in df.columns if c != 'student_id']
    R = df[item_ids].values
    return R, item_ids


def load_mastery_prob(model_name: str) -> np.ndarray:
    """鍔犺浇妯″瀷鎺屾彙姒傜巼 (N, K)"""
    path = PROJECT_ROOT / 'outputs' / f'{model_name}_mastery_prob.csv'
    df = pd.read_csv(path)
    return df[ATTR_NAMES].values


def load_params(model_name: str) -> tuple:
    """鍔犺浇 EM 妯″瀷鐨?s, g 鍙傛暟"""
    path = PROJECT_ROOT / 'outputs' / f'{model_name}_params.csv'
    df = pd.read_csv(path)
    return df['s'].values, df['g'].values


def compute_p_irt(theta: np.ndarray, a: np.ndarray,
                  b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """璁＄畻 IRT 3PL 鐪熷疄姒傜巼"""
    D = 1.7
    logit = theta @ a.T - b[None, :]
    p = c[None, :] + (1 - c[None, :]) / (1 + np.exp(-D * logit))
    return p


def compute_p_pred_dina(R: np.ndarray, Q: np.ndarray,
                        mastery_prob: np.ndarray,
                        s: np.ndarray, g: np.ndarray) -> np.ndarray:
    """璁＄畻 DINA 棰勬祴姒傜巼"""
    N, J = R.shape
    mastery_bin = (mastery_prob >= 0.5).astype(bool)
    Q_bool = Q.astype(bool)
    mastered = mastery_bin[:, None, :]
    needed = Q_bool[None, :, :]
    eta = (~needed | mastered).all(axis=2)
    P_pred = (1 - s[None, :]) * eta + g[None, :] * (~eta)
    return P_pred.astype(np.float32)


def compute_p_pred_wdina(R: np.ndarray, Q: np.ndarray,
                         soft_weights: np.ndarray,
                         mastery_prob: np.ndarray,
                         s: np.ndarray, g: np.ndarray) -> np.ndarray:
    """璁＄畻 wDINA 棰勬祴姒傜巼锛堣繛缁?畏锛?""
    EPS = 1e-8
    effective_w = Q * soft_weights
    log_mastery = np.log(np.clip(mastery_prob, EPS, 1))
    log_eta = log_mastery @ effective_w.T
    eta = np.exp(log_eta)
    P_pred = (1 - s[None, :]) * eta + g[None, :] * (1 - eta)
    return P_pred.astype(np.float32)


def compute_p_pred_gdina(R: np.ndarray, K: int) -> np.ndarray:
    """璁＄畻 G-DINA 棰勬祴姒傜巼"""
    N, J = R.shape
    C = 2 ** K
    item_params = np.load(PROJECT_ROOT / 'outputs' / 'gdina_item_params.npy', allow_pickle=True)
    reduced_maps = np.load(PROJECT_ROOT / 'outputs' / 'gdina_reduced_maps.npy', allow_pickle=True)
    post = np.load(PROJECT_ROOT / 'outputs' / 'gdina_post.npy')
    P_item = np.zeros((J, C))
    for j in range(J):
        P_item[j] = item_params[j][reduced_maps[j].astype(int)]
    P_pred = post @ P_item.T
    return P_pred.astype(np.float32)


def compute_p_pred_neural(model_class, model_path: str,
                          Q: np.ndarray, N: int, J: int, K: int,
                          is_conf: bool = False) -> np.ndarray:
    """鍔犺浇绁炵粡缃戠粶妯″瀷骞惰绠楅娴嬫鐜?""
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


def compute_theta_est(mastery_prob: np.ndarray) -> np.ndarray:
    """璁＄畻瀛︾敓鑳藉姏浠ｇ悊 胃_est锛堟帉鎻℃鐜囧潎鍊硷級"""
    return mastery_prob.mean(axis=1)


def compute_rmse(P_pred: np.ndarray, P_true: np.ndarray) -> float:
    """璁＄畻 RMSE"""
    return float(np.sqrt(((P_pred - P_true) ** 2).mean()))


def compute_spearman(theta: np.ndarray, P_pred: np.ndarray) -> float:
    """璁＄畻 胃 鎺掑簭涓€鑷存€?""
    theta_mean = theta.mean(axis=1)
    pred_acc = P_pred.mean(axis=1)
    rho, _ = spearmanr(theta_mean, pred_acc)
    return float(rho)


def train_calibrator(P_pred: np.ndarray, theta_est: np.ndarray,
                     R: np.ndarray, student_ids: np.ndarray) -> tuple:
    """璁粌鑳藉姏鎰熺煡 Platt Scaling 鏍″噯鍣?
    鍙傛暟:
        P_pred     鈥?(N*J,) 妯″瀷棰勬祴姒傜巼锛堝睍骞筹級
        theta_est  鈥?(N*J,) 瀛︾敓鑳藉姏浠ｇ悊锛堝睍骞筹級
        R          鈥?(N*J,) 鐪熷疄浣滅瓟锛堝睍骞筹級
        student_ids 鈥?(N*J,) 瀛︾敓绱㈠紩锛堢敤浜?GroupShuffleSplit锛?
    杩斿洖:
        model      鈥?璁粌濂界殑 LogisticRegression
        train_idx  鈥?璁粌闆嗙储寮?        test_idx   鈥?娴嬭瘯闆嗙储寮?    """
    X = np.column_stack([P_pred, theta_est])

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X, R, groups=student_ids))

    model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    model.fit(X[train_idx], R[train_idx])

    return model, train_idx, test_idx


def calibrate_predictions(model: LogisticRegression,
                          P_pred: np.ndarray,
                          theta_est: np.ndarray) -> np.ndarray:
    """浣跨敤鏍″噯鍣ㄩ娴嬫牎鍑嗗悗姒傜巼

    鍏紡: p_cal = 1 / (1 + exp(A * P_pred + B * theta_est + C))
    """
    X = np.column_stack([P_pred, theta_est])
    p_cal = model.predict_proba(X)[:, 1]
    return p_cal


def extract_coefficients(model: LogisticRegression) -> tuple:
    """鎻愬彇鏍″噯绯绘暟 A, B, C

    LogisticRegression 鍐崇瓥鍑芥暟: z = w1*x1 + w2*x2 + b
    姒傜巼: p = 1 / (1 + exp(-z)) = 1 / (1 + exp(-(w1*x1 + w2*x2 + b)))

    鎴戜滑闇€瑕佺殑褰㈠紡: p = 1 / (1 + exp(A*x1 + B*x2 + C))
    鎵€浠? A = -w1, B = -w2, C = -b
    """
    w = model.coef_[0]
    b = model.intercept_[0]
    A = -w[0]
    B = -w[1]
    C = -b
    return A, B, C


def plot_calibration_effect(results: dict, save_path: Path) -> None:
    """鐢熸垚鏍″噯鍓嶅悗瀵规瘮鏁ｇ偣鍥?""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model_names = ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']
    colors = ['#e74c3c', '#9b59b6', '#3498db', '#2ecc71', '#f39c12']

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    for idx, name in enumerate(model_names):
        r = results[name]
        P_irt = r['P_irt'].ravel()
        P_pred = r['P_pred'].ravel()
        P_cal = r['P_cal'].ravel()
        rmse_before = r['rmse_before']
        rmse_after = r['rmse_after']

        ax_before = axes[0, idx]
        ax_before.scatter(P_irt, P_pred, s=1, alpha=0.3, color=colors[idx])
        ax_before.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
        ax_before.set_xlim(0, 1)
        ax_before.set_ylim(0, 1)
        ax_before.set_xlabel('P_irt', fontsize=10)
        ax_before.set_ylabel('P_pred (鏍″噯鍓?', fontsize=10)
        ax_before.set_title(f'{name}\nRMSE={rmse_before:.4f}', fontsize=11, fontweight='bold')
        ax_before.grid(alpha=0.3)
        ax_before.set_aspect('equal')

        ax_after = axes[1, idx]
        ax_after.scatter(P_irt, P_cal, s=1, alpha=0.3, color=colors[idx])
        ax_after.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5)
        ax_after.set_xlim(0, 1)
        ax_after.set_ylim(0, 1)
        ax_after.set_xlabel('P_irt', fontsize=10)
        ax_after.set_ylabel('P_pred (鏍″噯鍚?', fontsize=10)
        ax_after.set_title(f'RMSE={rmse_after:.4f}', fontsize=11, fontweight='bold')
        ax_after.grid(alpha=0.3)
        ax_after.set_aspect('equal')

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  宸蹭繚瀛樻牎鍑嗘晥鏋滃姣斿浘 鈫?{save_path}")


def main():
    print("=" * 60)
    print("  鑳藉姏鎰熺煡 Platt Scaling 姒傜巼鏍″噯")
    print("=" * 60)

    print("\n姝ｅ湪鍔犺浇鏁版嵁...")
    theta = load_theta()
    a, b, c = load_item_params()
    R, item_ids = load_responses()
    Q = np.load(PROJECT_ROOT / 'outputs' / 'q_matrix_110.npy').astype(np.float32)
    Q_soft = np.load(PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy').astype(np.float32)

    N, J = R.shape
    K = Q.shape[1]
    print(f"  瀛︾敓: {N}, 棰樼洰: {J}, 灞炴€? {K}")

    print("\n璁＄畻 IRT 3PL 鐪熷疄姒傜巼...")
    P_irt = compute_p_irt(theta, a, b, c)
    print(f"  P_irt 鑼冨洿: [{P_irt.min():.4f}, {P_irt.max():.4f}]")

    student_ids = np.repeat(np.arange(N), J)

    results = {}

    print("\n" + "-" * 60)
    print("  澶勭悊 DINA...")
    mastery_prob = load_mastery_prob('dina')
    s, g = load_params('dina')
    P_pred = compute_p_pred_dina(R, Q, mastery_prob, s, g)
    theta_est_full = compute_theta_est(mastery_prob)
    theta_est_flat = np.repeat(theta_est_full, J)

    model, train_idx, test_idx = train_calibrator(
        P_pred.ravel(), theta_est_flat, R.ravel(), student_ids)
    A, B, C = extract_coefficients(model)
    P_cal = calibrate_predictions(model, P_pred.ravel(), theta_est_flat).reshape(N, J)

    results['DINA'] = {
        'P_pred': P_pred,
        'P_cal': P_cal,
        'P_irt': P_irt,
        'theta_est': theta_est_full,
        'rmse_before': compute_rmse(P_pred, P_irt),
        'rmse_after': compute_rmse(P_cal, P_irt),
        'spearman_before': compute_spearman(theta, P_pred),
        'spearman_after': compute_spearman(theta, P_cal),
        'A': A, 'B': B, 'C': C,
    }
    print(f"    鏍″噯鍓?RMSE: {results['DINA']['rmse_before']:.4f}, 鏍″噯鍚? {results['DINA']['rmse_after']:.4f}")
    print(f"    绯绘暟: A={A:.4f}, B={B:.4f}, C={C:.4f}")

    print("\n" + "-" * 60)
    print("  澶勭悊 G-DINA...")
    P_pred = compute_p_pred_gdina(R, K)
    mastery_prob_gdina = load_mastery_prob('gdina')
    theta_est_full = compute_theta_est(mastery_prob_gdina)
    theta_est_flat = np.repeat(theta_est_full, J)

    model, train_idx, test_idx = train_calibrator(
        P_pred.ravel(), theta_est_flat, R.ravel(), student_ids)
    A, B, C = extract_coefficients(model)
    P_cal = calibrate_predictions(model, P_pred.ravel(), theta_est_flat).reshape(N, J)

    results['G-DINA'] = {
        'P_pred': P_pred,
        'P_cal': P_cal,
        'P_irt': P_irt,
        'theta_est': theta_est_full,
        'rmse_before': compute_rmse(P_pred, P_irt),
        'rmse_after': compute_rmse(P_cal, P_irt),
        'spearman_before': compute_spearman(theta, P_pred),
        'spearman_after': compute_spearman(theta, P_cal),
        'A': A, 'B': B, 'C': C,
    }
    print(f"    鏍″噯鍓?RMSE: {results['G-DINA']['rmse_before']:.4f}, 鏍″噯鍚? {results['G-DINA']['rmse_after']:.4f}")
    print(f"    绯绘暟: A={A:.4f}, B={B:.4f}, C={C:.4f}")

    print("\n" + "-" * 60)
    print("  澶勭悊 NeuralCDM...")
    P_pred = compute_p_pred_neural(
        NeuralCDMv2,
        str(PROJECT_ROOT / 'outputs' / 'neuralcdm_best.pth'),
        Q, N, J, K, is_conf=False)
    mastery_prob_ncdm = load_mastery_prob('neuralcdm')
    theta_est_full = compute_theta_est(mastery_prob_ncdm)
    theta_est_flat = np.repeat(theta_est_full, J)

    model, train_idx, test_idx = train_calibrator(
        P_pred.ravel(), theta_est_flat, R.ravel(), student_ids)
    A, B, C = extract_coefficients(model)
    P_cal = calibrate_predictions(model, P_pred.ravel(), theta_est_flat).reshape(N, J)

    results['NeuralCDM'] = {
        'P_pred': P_pred,
        'P_cal': P_cal,
        'P_irt': P_irt,
        'theta_est': theta_est_full,
        'rmse_before': compute_rmse(P_pred, P_irt),
        'rmse_after': compute_rmse(P_cal, P_irt),
        'spearman_before': compute_spearman(theta, P_pred),
        'spearman_after': compute_spearman(theta, P_cal),
        'A': A, 'B': B, 'C': C,
    }
    print(f"    鏍″噯鍓?RMSE: {results['NeuralCDM']['rmse_before']:.4f}, 鏍″噯鍚? {results['NeuralCDM']['rmse_after']:.4f}")
    print(f"    绯绘暟: A={A:.4f}, B={B:.4f}, C={C:.4f}")

    print("\n" + "-" * 60)
    print("  澶勭悊 wDINA...")
    mastery_prob = load_mastery_prob('wdina')
    s, g = load_params('wdina')
    P_pred = compute_p_pred_wdina(R, Q, Q_soft, mastery_prob, s, g)
    theta_est_full = compute_theta_est(mastery_prob)
    theta_est_flat = np.repeat(theta_est_full, J)

    model, train_idx, test_idx = train_calibrator(
        P_pred.ravel(), theta_est_flat, R.ravel(), student_ids)
    A, B, C = extract_coefficients(model)
    P_cal = calibrate_predictions(model, P_pred.ravel(), theta_est_flat).reshape(N, J)

    results['wDINA'] = {
        'P_pred': P_pred,
        'P_cal': P_cal,
        'P_irt': P_irt,
        'theta_est': theta_est_full,
        'rmse_before': compute_rmse(P_pred, P_irt),
        'rmse_after': compute_rmse(P_cal, P_irt),
        'spearman_before': compute_spearman(theta, P_pred),
        'spearman_after': compute_spearman(theta, P_cal),
        'A': A, 'B': B, 'C': C,
    }
    print(f"    鏍″噯鍓?RMSE: {results['wDINA']['rmse_before']:.4f}, 鏍″噯鍚? {results['wDINA']['rmse_after']:.4f}")
    print(f"    绯绘暟: A={A:.4f}, B={B:.4f}, C={C:.4f}")

    print("\n" + "-" * 60)
    print("  澶勭悊 Conf-NeuralCDM...")
    P_pred = compute_p_pred_neural(
        ConfNeuralCDM,
        str(PROJECT_ROOT / 'outputs' / 'conf_neuralcdm_best.pth'),
        Q_soft, N, J, K, is_conf=True)
    mastery_prob_cncdm = load_mastery_prob('conf_neuralcdm')
    theta_est_full = compute_theta_est(mastery_prob_cncdm)
    theta_est_flat = np.repeat(theta_est_full, J)

    model, train_idx, test_idx = train_calibrator(
        P_pred.ravel(), theta_est_flat, R.ravel(), student_ids)
    A, B, C = extract_coefficients(model)
    P_cal = calibrate_predictions(model, P_pred.ravel(), theta_est_flat).reshape(N, J)

    results['Conf-NeuralCDM'] = {
        'P_pred': P_pred,
        'P_cal': P_cal,
        'P_irt': P_irt,
        'theta_est': theta_est_full,
        'rmse_before': compute_rmse(P_pred, P_irt),
        'rmse_after': compute_rmse(P_cal, P_irt),
        'spearman_before': compute_spearman(theta, P_pred),
        'spearman_after': compute_spearman(theta, P_cal),
        'A': A, 'B': B, 'C': C,
    }
    print(f"    鏍″噯鍓?RMSE: {results['Conf-NeuralCDM']['rmse_before']:.4f}, 鏍″噯鍚? {results['Conf-NeuralCDM']['rmse_after']:.4f}")
    print(f"    绯绘暟: A={A:.4f}, B={B:.4f}, C={C:.4f}")

    print("\n" + "=" * 60)
    print("  鏍″噯鏁堟灉姹囨€?)
    print("=" * 60)
    print(f"  {'妯″瀷':<18s}  {'RMSE(鍓?':<10s}  {'RMSE(鍚?':<10s}  {'螖RMSE':<10s}  {'蟻(鍓?':<8s}  {'蟻(鍚?':<8s}")
    print("-" * 70)
    for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        r = results[name]
        delta_rmse = r['rmse_before'] - r['rmse_after']
        print(f"  {name:<18s}  {r['rmse_before']:<10.4f}  {r['rmse_after']:<10.4f}  {delta_rmse:<10.4f}  {r['spearman_before']:<8.4f}  {r['spearman_after']:<8.4f}")
    print("=" * 70)

    print("\n  鏍″噯绯绘暟鍒嗘瀽:")
    print("-" * 60)
    print(f"  {'妯″瀷':<18s}  {'A(姒傜巼缂╂斁)':<14s}  {'B(鑳藉姏鍋忓樊)':<14s}  {'C(鎴窛)':<10s}")
    print("-" * 60)
    for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        r = results[name]
        print(f"  {name:<18s}  {r['A']:<14.4f}  {r['B']:<14.4f}  {r['C']:<10.4f}")
    print("=" * 60)

    print("\n  绯绘暟瑙ｉ噴:")
    print("    A > 0: 鏍″噯鍚庢鐜囨枩鐜囧彉缂擄紙杩囧害鑷俊淇锛?)
    print("    A < 0: 鏍″噯鍚庢鐜囨枩鐜囧彉闄★紙淇″績涓嶈冻淇锛?)
    print("    B > 0: 鑳藉姏瓒婇珮锛屾牎鍑嗗悗姒傜巼瓒婇珮锛堟鑳藉姏鏁堝簲锛?)
    print("    B < 0: 鑳藉姏瓒婇珮锛屾牎鍑嗗悗姒傜巼瓒婁綆锛堣礋鑳藉姏鏁堝簲锛?)

    print("\n姝ｅ湪淇濆瓨鏍″噯鍚庨娴嬫鐜?..")
    resp_df = pd.read_csv(PROJECT_ROOT / 'data' / 'processed' / 'irt_responses_110.csv')
    student_id_col = resp_df['student_id'].values

    for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        P_cal = results[name]['P_cal']
        cal_df = pd.DataFrame(P_cal, columns=item_ids)
        cal_df.insert(0, 'student_id', student_id_col)
        model_key = name.lower().replace('-', '')
        out_path = PROJECT_ROOT / 'outputs' / f'{model_key}_pred_calibrated.csv'
        cal_df.to_csv(out_path, index=False, encoding='utf-8')
        print(f"    宸蹭繚瀛?{name} 鏍″噯棰勬祴 鈫?{out_path}")

    print("\n姝ｅ湪淇濆瓨鏍″噯鏁堟灉缁熻琛?..")
    summary_rows = []
    for name in ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']:
        r = results[name]
        summary_rows.append({
            '妯″瀷': name,
            'RMSE_鏍″噯鍓?: round(r['rmse_before'], 4),
            'RMSE_鏍″噯鍚?: round(r['rmse_after'], 4),
            'RMSE_鏀瑰杽': round(r['rmse_before'] - r['rmse_after'], 4),
            '胃鎺掑簭涓€鑷存€鏍″噯鍓?: round(r['spearman_before'], 4),
            '胃鎺掑簭涓€鑷存€鏍″噯鍚?: round(r['spearman_after'], 4),
            '绯绘暟A': round(r['A'], 4),
            '绯绘暟B': round(r['B'], 4),
            '绯绘暟C': round(r['C'], 4),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_path = PROJECT_ROOT / 'outputs' / 'calibration_summary.csv'
    summary_df.to_csv(summary_path, index=False, encoding='utf-8')
    print(f"  宸蹭繚瀛樻牎鍑嗘晥鏋滅粺璁¤〃 鈫?{summary_path}")

    print("\n姝ｅ湪鐢熸垚鏍″噯鏁堟灉瀵规瘮鍥?..")
    fig_path = PROJECT_ROOT / 'outputs' / 'figures' / 'calibration_effect.png'
    plot_calibration_effect(results, fig_path)

    print("\n姒傜巼鏍″噯瀹屾垚")


if __name__ == '__main__':
    main()

