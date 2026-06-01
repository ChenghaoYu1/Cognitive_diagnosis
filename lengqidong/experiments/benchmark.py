"""
四模型对比实验脚本
====================

功能: 汇总 DINA / NeuralCDM / wDINA / Conf-NeuralCDM 的评估指标，
      输出对比表格和柱状图，作为论文第4章实验结果章节的核心数据来源。

输入:
  data/processed/student_mastery_true.csv       (真实掌握向量)
  data/processed/irt_responses_110.csv          (作答矩阵)
  outputs/q_matrix.npy                          (二值 Q 矩阵)
  outputs/dina_mastery_prob.csv                 (DINA 掌握概率)
  outputs/neuralcdm_mastery_prob.csv            (NeuralCDM 掌握概率)
  outputs/wdina_mastery_prob.csv                (wDINA 掌握概率)
  outputs/conf_neuralcdm_mastery_prob.csv       (Conf-NeuralCDM 掌握概率)

输出:
  outputs/model_comparison.csv                  (对比表格)
  outputs/figures/model_comparison.png          (对比柱状图)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
from sklearn.utils import resample
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# ─────────────────────────────────────────────────────────────
# 常量
# ─────────────────────────────────────────────────────────────

MODEL_NAMES = ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']

MODEL_FILES = {
    'DINA': 'dina_mastery_prob.csv',
    'G-DINA': 'gdina_mastery_prob.csv',
    'NeuralCDM': 'neuralcdm_mastery_prob.csv',
    'wDINA': 'wdina_mastery_prob.csv',
    'Conf-NeuralCDM': 'conf_neuralcdm_mastery_prob.csv',
}

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']

ATTR_LABELS = ['记忆', '理解', '应用', '分析', '评价', '创造']

N_ATTRS = 6
EPS_RESCALE = 1e-8


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


# ─────────────────────────────────────────────────────────────
# 加载函数
# ─────────────────────────────────────────────────────────────


def load_model_results(model_name: str) -> np.ndarray | None:
    """加载单个模型的连续掌握概率矩阵

    输入:
        model_name — 模型名（如 'DINA'）

    返回:
        ndarray (100, 6) 或 None（文件不存在时）
    """
    path = get_project_root() / 'outputs' / MODEL_FILES[model_name]
    if not path.exists():
        print(f"  [警告] {path.name} 不存在，跳过 {model_name}")
        return None
    df = pd.read_csv(path)
    if not all(c in df.columns for c in ATTR_NAMES):
        print(f"  [警告] {path.name} 缺少必要列，跳过 {model_name}")
        return None
    return df[ATTR_NAMES].values


def load_true_mastery() -> np.ndarray:
    """加载真实掌握向量

    返回:
        ndarray (100, 6) 0/1
    """
    path = get_project_root() / 'data' / 'processed' / 'student_mastery_true.csv'
    df = pd.read_csv(path)
    return df[ATTR_NAMES].values


def load_response_matrix() -> tuple[np.ndarray, list[str]]:
    """加载作答矩阵

    返回:
        R — (100, 110) 0/1
        item_ids — 86 个 item_id
    """
    path = get_project_root() / 'data' / 'processed' / 'irt_responses_110.csv'
    df = pd.read_csv(path)
    item_ids = [c for c in df.columns if c != 'student_id']
    return df[item_ids].values, item_ids


def load_q_matrix() -> np.ndarray:
    """加载二值 Q 矩阵

    返回:
        ndarray (110, 6) 0/1
    """
    return np.load(get_project_root() / 'outputs' / 'q_matrix_110.npy')


def load_q_soft() -> np.ndarray:
    """加载软权重矩阵（LLM 置信度权重）

    返回:
        ndarray (110, 6) 值 ∈ {0, 0.33, 0.67, 1.0}
    """
    return np.load(get_project_root() / 'outputs' / 'q_soft_weights_110.npy')


def load_gdina_params() -> tuple:
    """加载 G-DINA 的参数文件用于还原原生预测 ACC 计算

    返回:
        item_params  — list of arrays，每道题的 P_jt 参数
        reduced_maps — 简约映射
        post         — (N, C) 后验分布
        K            — 属性数
    """
    project_root = get_project_root()
    params_path = project_root / 'outputs' / 'gdina_item_params.npy'
    maps_path = project_root / 'outputs' / 'gdina_reduced_maps.npy'
    post_path = project_root / 'outputs' / 'gdina_post.npy'

    if not all(p.exists() for p in [params_path, maps_path, post_path]):
        return None, None, None, None

    item_params = np.load(params_path, allow_pickle=True)
    reduced_maps = np.load(maps_path, allow_pickle=True)
    post = np.load(post_path)
    K = 6
    return item_params, reduced_maps, post, K


def compute_gdina_pred_acc(R: np.ndarray, item_params, reduced_maps, post, K: int) -> float:
    """G-DINA 原生预测 ACC 计算

    使用边际预测概率: P_pred(i,j) = sum_c post_ic × P(R_ij=1|α_c)
    其中 P(R_ij=1|α_c) = item_params[j][reduced_maps[j][c]]

    参数:
        R            — (N, J) 作答矩阵
        item_params  — list of arrays
        reduced_maps — list of arrays
        post         — (N, C) 后验分布
        K            — 属性数

    返回:
        pred_acc — 预测准确率
    """
    N, J = R.shape
    C = 2 ** K

    P_item = np.zeros((J, C))
    for j in range(J):
        map_j = reduced_maps[j].astype(int)
        P_item[j] = item_params[j][map_j]

    pred_prob = post @ P_item.T
    pred_R = (pred_prob >= 0.5).astype(int)
    return float((pred_R == R).mean())


# ─────────────────────────────────────────────────────────────
# 评估指标
# ─────────────────────────────────────────────────────────────


def compute_native_pred_acc(mastery_prob: np.ndarray,
                             R: np.ndarray,
                             q_matrix: np.ndarray,
                             q_soft: np.ndarray) -> float:
    """计算模型原生 pred_acc（wDINA/Conf-NeuralCDM 使用加权 η 公式）

    公式: η_ij = prod_k α_ik^(Q_jk × c_jk), 阈值 0.5
    对 DINA/NeuralCDM 退化为标准 AND 门（c 全为 1 时的加权公式等价于 DINA）

    参数:
        mastery_prob — (N, K) 连续掌握概率
        R            — (N, J) 作答矩阵
        q_matrix     — (J, K) 二值 Q 矩阵
        q_soft       — (J, K) 软权重矩阵

    返回:
        pred_acc_native — 模型自身公式下的预测准确率
    """
    mastery_clip = np.clip(mastery_prob, EPS_RESCALE, None)
    log_alpha = np.log(mastery_clip)  # (N, K)
    effective_w = q_matrix.astype(float) * q_soft  # (J, K)
    log_eta = log_alpha @ effective_w.T  # (N, J)
    eta = np.exp(np.clip(log_eta, -20, 20))
    pred_R = (eta >= 0.5).astype(int)
    return float((pred_R == R).mean())


def compute_metrics(mastery_prob: np.ndarray,
                    true_mastery: np.ndarray,
                    R: np.ndarray,
                    q_matrix: np.ndarray,
                    q_soft: np.ndarray = None,
                    gdina_params: tuple = None) -> dict | None:
    """计算模型的完整评估指标

    参数:
        mastery_prob  — (100, 6) 连续掌握概率
        true_mastery  — (100, 6) 真实 0/1 掌握
        R             — (100, 110) 真实作答
        q_matrix      — (110, 6) 二值 Q 矩阵
        q_soft        — (110, 6) 软权重（可选，用于模型原生 pred_acc）
        gdina_params  — (item_params, reduced_maps, post, K) G-DINA 原生参数

    返回:
        metrics 字典
    """
    mastery_bin = (mastery_prob >= 0.5).astype(int)

    acc_per_attr = (mastery_bin == true_mastery).mean(axis=0)
    avg_attr_acc = float(acc_per_attr.mean())

    q_bool = q_matrix.astype(bool)
    mastered_bool = mastery_bin[:, None, :].astype(bool)
    eta = (~q_bool[None, :, :] | mastered_bool).all(axis=2)
    pred_R = eta.astype(int)
    pred_acc = float((pred_R == R).mean())

    if gdina_params is not None:
        item_params, reduced_maps, post, K = gdina_params
        pred_acc_native = compute_gdina_pred_acc(R, item_params, reduced_maps, post, K)
    elif q_soft is not None:
        pred_acc_native = compute_native_pred_acc(mastery_prob, R, q_matrix, q_soft)
    else:
        pred_acc_native = pred_acc

    rmse = float(np.sqrt(((mastery_prob - true_mastery) ** 2).mean()))

    auc_per_attr = np.zeros(mastery_prob.shape[1])
    for k in range(mastery_prob.shape[1]):
        if len(np.unique(true_mastery[:, k])) == 2:
            auc_per_attr[k] = roc_auc_score(true_mastery[:, k], mastery_prob[:, k])
        else:
            auc_per_attr[k] = float('nan')
    avg_auc = float(np.nanmean(auc_per_attr))

    return {
        'attr_acc': acc_per_attr,
        'avg_attr_acc': avg_attr_acc,
        'pred_acc': pred_acc,
        'pred_acc_native': pred_acc_native,
        'rmse': rmse,
        'auc_per_attr': auc_per_attr,
        'avg_auc': avg_auc,
    }


def compute_bootstrap_ci(metrics_fn, mastery_prob, true_mastery, R,
                         q_matrix, q_soft=None,
                         n_bootstrap=1000, alpha=0.05):
    """Bootstrap 重采样计算各指标置信区间

    参数:
        metrics_fn     — 计算指标的函数（接收与 compute_metrics 相同的参数）
        mastery_prob   — (N, K) 掌握概率
        true_mastery   — (N, K) 真实掌握
        R              — (N, J) 作答矩阵
        q_matrix       — (J, K) Q 矩阵
        q_soft         — (J, K) 软权重（可选）
        n_bootstrap    — 重采样次数
        alpha          — 显著性水平（默认 0.05 即 95% CI）

    返回:
        { metric_key: (ci_lower, ci_upper) }
    """
    N = mastery_prob.shape[0]
    boot_metrics = []

    for i in range(n_bootstrap):
        idx = resample(np.arange(N), replace=True, n_samples=N)
        m = metrics_fn(mastery_prob[idx], true_mastery[idx],
                       R[idx], q_matrix, q_soft)
        boot_metrics.append(m)

    ci = {}
    keys = ['avg_attr_acc', 'pred_acc', 'pred_acc_native', 'rmse', 'avg_auc']
    for key in keys:
        values = [bm[key] for bm in boot_metrics]
        ci[key] = (
            round(float(np.percentile(values, 100 * alpha / 2)), 4),
            round(float(np.percentile(values, 100 * (1 - alpha / 2))), 4),
        )
    return ci


# ─────────────────────────────────────────────────────────────
# 表格构建
# ─────────────────────────────────────────────────────────────


def build_comparison_table(
    metrics_dict: dict[str, dict],
    ci_dict: dict[str, dict] = None,
) -> pd.DataFrame:
    """汇总各模型指标为 DataFrame

    参数:
        metrics_dict — { model_name: metrics_dict }
        ci_dict     — { model_name: { metric: (lo, hi) } } 置信区间

    返回:
        DataFrame，行为各模型，列为各指标
    """
    rows = []
    for model_name in MODEL_NAMES:
        if model_name not in metrics_dict:
            rows.append({'模型': model_name, **{a: None for a in ATTR_NAMES},
                         '平均属性': None, '预测ACC': None, '预测ACC(原生)': None})
            continue
        m = metrics_dict[model_name]
        row = {'模型': model_name}
        for name, val in zip(ATTR_NAMES, m['attr_acc']):
            row[name] = round(val, 4)
        row['平均属性'] = round(m['avg_attr_acc'], 4)
        row['预测ACC'] = round(m['pred_acc'], 4)
        row['预测ACC(原生)'] = round(m['pred_acc_native'], 4)
        row['AUC'] = round(m['avg_auc'], 4)

        if ci_dict and model_name in ci_dict:
            ci = ci_dict[model_name]
            row['属性CI'] = f"[{ci['avg_attr_acc'][0]:.3f}, {ci['avg_attr_acc'][1]:.3f}]"
            row['预测CI'] = f"[{ci['pred_acc'][0]:.3f}, {ci['pred_acc'][1]:.3f}]"
            row['AUC_CI'] = f"[{ci['avg_auc'][0]:.3f}, {ci['avg_auc'][1]:.3f}]"
        rows.append(row)

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# 柱状图
# ─────────────────────────────────────────────────────────────


def plot_comparison(df: pd.DataFrame, save_path: Path) -> None:
    """生成模型对比柱状图

    参数:
        df — 对比表格 DataFrame
        save_path — 图片保存路径
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # 选取有数据的模型
    plot_df = df.dropna(subset=['平均属性']).copy()
    if plot_df.empty:
        print("  [警告] 无可用模型数据，跳过绘图")
        return

    model_names = plot_df['模型'].tolist()
    n_models = len(model_names)

    # 9 列: 6 属性 + 平均属性 + 预测ACC + AUC
    groups = ATTR_LABELS + ['平均属性', '预测ACC', 'AUC']
    n_groups = len(groups)
    group_keys = ATTR_NAMES + ['平均属性', '预测ACC', 'AUC']

    colors = ['#e74c3c', '#9b59b6', '#3498db', '#2ecc71', '#f39c12']

    fig, ax = plt.subplots(figsize=(18, 7))

    bar_width = 0.8 / n_models
    x = np.arange(n_groups)

    for i, model_name in enumerate(model_names):
        row = plot_df[plot_df['模型'] == model_name].iloc[0]
        values = [row[k] if not pd.isna(row.get(k)) else 0 for k in group_keys]
        offset = (i - (n_models - 1) / 2) * bar_width
        bars = ax.bar(x + offset, values, bar_width, label=model_name,
                      color=colors[i % len(colors)], alpha=0.85)

        # 柱顶数值（水平显示，字号 9）
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=9,
                        rotation=0)

    # y=0.5 随机猜测基线
    ax.axhline(y=0.5, color='gray', linestyle='--', linewidth=1, alpha=0.6)
    ax.text(n_groups - 0.5, 0.49, '随机猜测基线', color='gray', fontsize=9,
            ha='right', va='top')

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('属性诊断准确率', fontsize=12)
    ax.set_title('五模型认知诊断性能对比 | 多维 IRT 模拟数据 | 100 名学生 × 110 道题',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='upper right', ncol=4)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(str(save_path), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  已保存对比柱状图 → {save_path}")


# ─────────────────────────────────────────────────────────────
# 打印格式化表格
# ─────────────────────────────────────────────────────────────


def print_table(df: pd.DataFrame) -> None:
    """在控制台打印对齐的对比表格（含原生 pred_acc 和 Bootstrap CI）"""
    print()
    print("=" * 120)
    print("  四模型对比实验结果")
    print("=" * 120)

    # 所有需要打印的行
    rows_to_print = [
        (ATTR_LABELS, ATTR_NAMES),
        (['平均属性'], ['平均属性']),
        (['预测ACC(统一)'], ['预测ACC']),
        (['预测ACC(原生)'], ['预测ACC(原生)']),
        (['AUC'], ['AUC']),
    ]

    for labels, keys in rows_to_print:
        for label, key in zip(labels, keys):
            row_str = f"{label:<14s}"
            for m in MODEL_NAMES:
                entry = df[df['模型'] == m]
                if entry.empty or pd.isna(entry[key].iloc[0]):
                    row_str += f"  {'未训练':<16s}"
                else:
                    val = entry[key].iloc[0]
                    row_str += f"  {val:<16.4f}"
            print(row_str)

    # Bootstrap CI 行
    if '属性CI' in df.columns:
        print("-" * 120)
        for ci_key, label in [('属性CI', '属性 95% CI'), ('预测CI', '预测 95% CI'), ('AUC_CI', 'AUC 95% CI')]:
            row_str = f"{label:<14s}"
            for m in MODEL_NAMES:
                entry = df[df['模型'] == m]
                if entry.empty or pd.isna(entry.get(ci_key, np.nan)).iloc[0] if ci_key in entry.columns else True:
                    row_str += f"  {'--':<16s}"
                else:
                    row_str += f"  {entry[ci_key].iloc[0]:<16s}"
            print(row_str)

    print("=" * 120)
    print()


# ─────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────


def main():
    """主流程: 加载数据 → 逐模型评估 → 输出表格和柱状图"""
    project_root = get_project_root()

    print("正在加载公共数据...")
    true_mastery = load_true_mastery()
    R, item_ids = load_response_matrix()
    q_matrix = load_q_matrix()
    q_soft = load_q_soft()
    print(f"  真实掌握: {true_mastery.shape}")
    print(f"  作答矩阵: {R.shape}")
    print(f"  Q 矩阵:   {q_matrix.shape}")
    print(f"  软权重:   {q_soft.shape}")

    gdina_params = load_gdina_params()
    if gdina_params[0] is not None:
        print(f"  G-DINA 参数已加载")

    print("\n正在评估各模型...")
    metrics_dict = {}
    for model_name in MODEL_NAMES:
        mastery_prob = load_model_results(model_name)
        if mastery_prob is None:
            continue

        if model_name == 'G-DINA':
            metrics = compute_metrics(mastery_prob, true_mastery, R, q_matrix, None, gdina_params)
        elif model_name in ('wDINA', 'Conf-NeuralCDM'):
            metrics = compute_metrics(mastery_prob, true_mastery, R, q_matrix, q_soft)
        else:
            metrics = compute_metrics(mastery_prob, true_mastery, R, q_matrix)
        metrics_dict[model_name] = metrics

        acc_str = ', '.join(f'{a:.3f}' for a in metrics['attr_acc'])
        auc_str = ', '.join(f'{a:.3f}' for a in metrics['auc_per_attr'])
        print(f"  {model_name:15s}: attr_acc=[{acc_str}]  "
              f"avg={metrics['avg_attr_acc']:.4f}  "
              f"pred_acc={metrics['pred_acc']:.4f}  "
              f"pred_acc_native={metrics['pred_acc_native']:.4f}  "
              f"rmse={metrics['rmse']:.4f}  "
              f"auc={metrics['avg_auc']:.4f}")

    print("\n  计算 Bootstrap 95% 置信区间 (n=1000) ...")
    ci_dict = {}
    for model_name in MODEL_NAMES:
        if model_name not in metrics_dict:
            continue
        mastery_prob = load_model_results(model_name)
        if model_name == 'G-DINA':
            ci = compute_bootstrap_ci(
                lambda mp, tm, rr, qm, qs=None, gp=gdina_params: compute_metrics(mp, tm, rr, qm, qs, gp),
                mastery_prob, true_mastery, R, q_matrix, None, n_bootstrap=1000)
        elif model_name in ('wDINA', 'Conf-NeuralCDM'):
            qs = q_soft
            ci = compute_bootstrap_ci(
                lambda mp, tm, rr, qm, qs=qs: compute_metrics(mp, tm, rr, qm, qs),
                mastery_prob, true_mastery, R, q_matrix, qs, n_bootstrap=1000)
        else:
            ci = compute_bootstrap_ci(
                lambda mp, tm, rr, qm, qs=None: compute_metrics(mp, tm, rr, qm, qs),
                mastery_prob, true_mastery, R, q_matrix, None, n_bootstrap=1000)

        ci_dict[model_name] = ci

        print(f"  {model_name:15s}: attr={ci['avg_attr_acc']}  "
              f"pred={ci['pred_acc']}  auc={ci['avg_auc']}")

    df = build_comparison_table(metrics_dict, ci_dict)

    csv_path = project_root / 'outputs' / 'model_comparison.csv'
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_cols = ['模型'] + ATTR_NAMES + ['平均属性', '预测ACC', '预测ACC(原生)', 'AUC']
    df[csv_cols].to_csv(csv_path, index=False, encoding='utf-8')
    print(f"\n  已保存对比表格 → {csv_path}")

    ci_rows = []
    for model_name in MODEL_NAMES:
        if model_name not in ci_dict:
            continue
        ci = ci_dict[model_name]
        ci_rows.append({
            'model': model_name,
            'attr_lo': ci['avg_attr_acc'][0], 'attr_hi': ci['avg_attr_acc'][1],
            'pred_lo': ci['pred_acc'][0], 'pred_hi': ci['pred_acc'][1],
            'auc_lo': ci['avg_auc'][0], 'auc_hi': ci['avg_auc'][1],
        })
    ci_csv = project_root / 'outputs' / 'bootstrap_ci.csv'
    pd.DataFrame(ci_rows).to_csv(ci_csv, index=False, encoding='utf-8')
    print(f"  已保存 Bootstrap CI → {ci_csv}")

    print_table(df)

    # 6. 生成柱状图
    print("正在生成对比柱状图...")
    fig_path = project_root / 'outputs' / 'figures' / 'model_comparison.png'
    plot_comparison(df, fig_path)

    print("benchmark 实验完成")


if __name__ == '__main__':
    main()
