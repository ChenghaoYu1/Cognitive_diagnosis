"""
作答矩阵生成器
================
功能: 用三维 3PL 公式计算 100x110 答对概率，采样生成 0/1 作答矩阵，质量校验

输入:
  data/processed/student_theta.csv     (student_id, theta1, theta2, theta3)
  data/processed/item_params_calibrated.csv  (校准后的参数，优先)
  data/processed/item_params.csv       (初始参数，备选)

输出:
  data/processed/irt_responses_110_v1.csv   (初版，用于校准)
  data/processed/irt_responses_110.csv      (最终版，校准后)
  outputs/figures/data_quality_scatter.png

核心公式:
  logit[i,j] = a1_j * theta1_i + a2_j * theta2_i + a3_j * theta3_i - b_j
  P[i,j] = c_j + (1 - c_j) / (1 + exp(-1.7 * logit[i,j]))
  R[i,j] = 1 if random() < P[i,j] else 0
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


RANDOM_SEED = 123

CORRECT_RATE_LOW = 0.40
CORRECT_RATE_HIGH = 0.55
THETA_CORR_MIN = 0.4
B_CORR_MAX = -0.3


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_data(use_calibrated: bool = False) -> tuple:
    theta_df = pd.read_csv(get_project_root() / 'data' / 'processed' / 'student_theta.csv')
    student_ids = theta_df['student_id'].tolist()
    theta = theta_df[['theta1', 'theta2', 'theta3']].values

    calibrated_path = get_project_root() / 'data' / 'processed' / 'item_params_calibrated.csv'
    initial_path = get_project_root() / 'data' / 'processed' / 'item_params.csv'
    
    if use_calibrated and calibrated_path.exists():
        item_df = pd.read_csv(calibrated_path)
        print("  使用校准后的 IRT 参数")
    else:
        item_df = pd.read_csv(initial_path)
        print("  使用初始 IRT 参数")
    
    item_ids = item_df['item_id'].tolist()
    params = item_df[['a1', 'a2', 'a3', 'b', 'c']].values

    return theta, params, student_ids, item_ids


def compute_probabilities(theta: np.ndarray, params: np.ndarray) -> np.ndarray:
    A = params[:, :3]
    b = params[:, 3]
    c = params[:, 4]

    logit = theta @ A.T - b
    P = c + (1.0 - c) / (1.0 + np.exp(-1.7 * logit))
    return P


def generate_responses(theta: np.ndarray, params: np.ndarray, seed: int = None) -> np.ndarray:
    P = compute_probabilities(theta, params)
    rng = np.random.default_rng(seed or RANDOM_SEED)
    R = (rng.random(P.shape) < P).astype(int)
    return R


def validate_quality(R: np.ndarray, theta: np.ndarray, params: np.ndarray) -> dict:
    result = {}

    overall_rate = float(R.mean())
    result['overall_rate'] = overall_rate
    result['overall_ok'] = CORRECT_RATE_LOW <= overall_rate <= CORRECT_RATE_HIGH

    student_rates = R.mean(axis=1)
    theta_mean = theta.mean(axis=1)
    corr_t, p_t = pearsonr(theta_mean, student_rates)
    result['theta_corr'] = corr_t
    result['theta_p'] = p_t
    result['theta_corr_ok'] = corr_t > THETA_CORR_MIN

    item_rates = R.mean(axis=0)
    b_vals = params[:, 3]
    corr_b, p_b = pearsonr(b_vals, item_rates)
    result['b_corr'] = corr_b
    result['b_p'] = p_b
    result['b_corr_ok'] = corr_b < B_CORR_MAX

    result['all_pass'] = (result['overall_ok'] and result['theta_corr_ok'] and result['b_corr_ok'])

    return result


def plot_quality(R: np.ndarray, theta: np.ndarray, params: np.ndarray, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    student_rates = R.mean(axis=1)
    theta_mean = theta.mean(axis=1)
    corr_t, p_t_val = pearsonr(theta_mean, student_rates)

    item_rates = R.mean(axis=0)
    b_vals = params[:, 3]
    corr_b, p_b_val = pearsonr(b_vals, item_rates)

    z_t = np.polyfit(theta_mean, student_rates, 1)
    poly_t = np.poly1d(z_t)
    z_b = np.polyfit(b_vals, item_rates, 1)
    poly_b = np.poly1d(z_b)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    ax1.scatter(theta_mean, student_rates, alpha=0.6, s=30, c='#e74c3c', label='_')
    x_sorted = np.sort(theta_mean)
    ax1.plot(x_sorted, poly_t(x_sorted), 'r--', linewidth=1.5, label='趋势线')

    ax1.axvline(x=-0.5, color='gray', linestyle=':', linewidth=1, alpha=0.6)
    ax1.axvline(x=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.6)

    ax1.set_xlim(-3, 3)
    ax1.set_ylim(0, 1.05)
    ax1.set_xlabel(r'$\bar{\theta}$（学生平均能力）', fontsize=11)
    ax1.set_ylabel('答题正确率', fontsize=11)
    ax1.set_title('学生能力 vs 正确率', fontsize=12)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    p_text_t = f'$p < 0.001$' if p_t_val < 0.001 else f'$p = {p_t_val:.3f}$'
    stats_text_t = f'$r = {corr_t:.3f}$\n{p_text_t}'
    ax1.text(0.05, 0.95, stats_text_t, transform=ax1.transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    ax1.text(0.95, 0.05, '$N = 100$ 名学生', transform=ax1.transAxes,
             ha='right', fontsize=10, color='gray')

    ax2.scatter(b_vals, item_rates, alpha=0.6, s=30, c='#3498db', label='_')
    x_sorted_b = np.sort(b_vals)
    ax2.plot(x_sorted_b, poly_b(x_sorted_b), 'b--', linewidth=1.5, label='趋势线')

    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel(r'$b$（题目难度参数）', fontsize=11)
    ax2.set_ylabel('答题正确率', fontsize=11)
    ax2.set_title('题目难度 vs 正确率', fontsize=12)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    p_text_b = f'$p < 0.001$' if p_b_val < 0.001 else f'$p = {p_b_val:.3f}$'
    stats_text_b = f'$r = {corr_b:.3f}$\n{p_text_b}'
    ax2.text(0.05, 0.95, stats_text_b, transform=ax2.transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

    ax2.text(0.95, 0.05, '110 道题目', transform=ax2.transAxes,
             ha='right', fontsize=10, color='gray')

    plt.suptitle('作答数据质量校验 | 三维IRT模型模拟 | 100名学生 x 110道题',
                 fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存质量校验图 -> {save_path}")


def print_validation(result: dict) -> None:
    print()
    print("=" * 60)
    print("  数据质量校验报告")
    print("=" * 60)

    rate = result['overall_rate']
    print(f"\n  1) 整体正确率: {rate:.2%}")
    print(f"     期望范围: {CORRECT_RATE_LOW:.0%} ~ {CORRECT_RATE_HIGH:.0%}")
    if result['overall_ok']:
        print(f"     [通过]")
    else:
        print(f"     [警告] 整体正确率 {rate:.2%} 超出预期范围")

    print(f"\n  2) 学生能力 vs 正确率: r={result['theta_corr']:.4f}, p={result['theta_p']:.2e}")
    print(f"     期望: r > {THETA_CORR_MIN}")
    if result['theta_corr_ok']:
        print(f"     [通过]")
    else:
        print(f"     [警告] 学生能力与正确率相关性不足")

    print(f"\n  3) 题目难度 vs 正确率: r={result['b_corr']:.4f}, p={result['b_p']:.2e}")
    print(f"     期望: r < {B_CORR_MAX}")
    if result['b_corr_ok']:
        print(f"     [通过]")
    else:
        print(f"     [警告] 题目难度与正确率相关性不足")

    print()
    if result['all_pass']:
        print("  [OK] 数据质量校验全部通过")
    else:
        print("  [FAIL] 部分校验未通过")
    print("=" * 60)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=None, help='随机种子')
    parser.add_argument('--calibrated', action='store_true', help='使用校准后的参数')
    parser.add_argument('--v1', action='store_true', help='生成初版作答矩阵（用于校准）')
    args = parser.parse_args()

    project_root = get_project_root()
    
    if args.v1:
        output_csv = project_root / 'data' / 'processed' / 'irt_responses_110_v1.csv'
    else:
        output_csv = project_root / 'data' / 'processed' / 'irt_responses_110.csv'
    output_fig = project_root / 'outputs' / 'figures' / 'data_quality_scatter.png'

    print("正在加载数据...")
    theta, params, student_ids, item_ids = load_data(use_calibrated=args.calibrated)
    print(f"  学生能力: {theta.shape}")
    print(f"  IRT 参数: {params.shape}")
    print(f"  学生数: {len(student_ids)}, 题目数: {len(item_ids)}")

    print("\n正在生成作答矩阵...")
    R = generate_responses(theta, params, seed=args.seed)
    print(f"  作答矩阵: {R.shape}")

    df = pd.DataFrame(R, columns=item_ids)
    df.insert(0, 'student_id', student_ids)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"  已保存 -> {output_csv}")

    result = validate_quality(R, theta, params)
    print_validation(result)

    print("\n正在生成质量校验图...")
    plot_quality(R, theta, params, output_fig)

    print(f"\n  作答矩阵 shape: {R.shape}")
    print(f"  整体正确率: {result['overall_rate']:.2%}")
    print(f"  学生-能力 r: {result['theta_corr']:.4f}  (p={result['theta_p']:.2e})")
    print(f"  难度-正确率 r: {result['b_corr']:.4f}  (p={result['b_p']:.2e})")
    print(f"  校验状态: {'[通过]' if result['all_pass'] else '[失败]'}")


if __name__ == '__main__':
    main()