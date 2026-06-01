"""2
模拟学生生成器
===============
功能:
  1. 生成 100 名学生的三维能力 θ₁, θ₂, θ₃ ~ N(0,1)
  2. 统计检验（均值/标准差/正数比例），不通过则重采样
  3. 映射为六大布鲁姆属性 0/1 真实掌握向量

输入:  无
输出:
  data/processed/student_theta.csv         （100 行: student_id, theta1, theta2, theta3）
  data/processed/student_mastery_true.csv  （100 行: student_id, memory, comprehension, ...）
"""

import numpy as np
import pandas as pd
from pathlib import Path


# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────
N_STUDENTS = 100
N_DIMS = 3
MAX_ATTEMPTS = 1000
SEED_DEFAULT = 42

# 统计检验阈值
MEAN_LIMIT = 0.2
STD_LOWER = 0.9
STD_UPPER = 1.1
POS_RATIO_LOWER = 0.4
POS_RATIO_UPPER = 0.6


def get_project_root() -> Path:
    """获取项目根目录（lengqidong/）"""
    return Path(__file__).resolve().parent.parent


def read_seed() -> int:
    """从 configs/default.yaml 尝试读取随机种子，不存在则使用默认值 42

    尝试读取的 YAML 格式:
        random_seed: 42
    """
    config_path = get_project_root() / 'configs' / 'default.yaml'
    if config_path.exists():
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if 'random_seed' in line:
                        seed = int(line.split(':')[1].strip())
                        print(f"  从 {config_path} 读取随机种子: {seed}")
                        return seed
        except Exception as e:
            print(f"  读取配置文件失败: {e}，使用默认种子 {SEED_DEFAULT}")
    return SEED_DEFAULT


def sample_students(rng: np.random.Generator) -> np.ndarray:
    """生成 100 名学生的三维能力 θ，返回形状 (100, 3) 的数组

    每个维度独立从 N(0,1) 采样。
    返回后需调用 validate_sample() 进行统计检验。

    参数:
        rng: NumPy 随机数生成器

    返回:
        theta: 形状 (100, 3) 的数组，每行代表一个学生，列依次为 θ₁, θ₂, θ₃
    """
    return rng.normal(loc=0.0, scale=1.0, size=(N_STUDENTS, N_DIMS))


def validate_sample(theta: np.ndarray) -> bool:
    """对 θ 矩阵进行三项统计检验，全部通过返回 True

    检验项:
        1. 均值偏移检验: 每个维度的均值绝对值 < 0.2
        2. 离散度检验: 每个维度的标准差 ∈ [0.9, 1.1]
        3. 比例检验: 每个维度正数比例 ∈ [0.4, 0.6]

    参数:
        theta: 形状 (100, 3) 的数组

    返回:
        全部通过返回 True，否则返回 False
    """
    means = theta.mean(axis=0)
    stds = theta.std(axis=0)
    pos_ratios = (theta > 0).mean(axis=0)

    mean_ok = np.all(np.abs(means) < MEAN_LIMIT)
    std_ok = np.all((stds >= STD_LOWER) & (stds <= STD_UPPER))
    ratio_ok = np.all((pos_ratios >= POS_RATIO_LOWER) & (pos_ratios <= POS_RATIO_UPPER))

    return mean_ok and std_ok and ratio_ok


def map_to_mastery(theta: np.ndarray) -> pd.DataFrame:
    """将三维 θ 映射为六大布鲁姆属性的 0/1 掌握向量

    映射规则:
        memory:        θ₁ > 0
        comprehension: θ₁ > 0.5
        application:   θ₂ > 0
        analysis:      θ₂ > 0.5
        evaluation:    θ₃ > 0
        creation:      θ₃ > 0.5

    参数:
        theta: 形状 (100, 3) 的数组，列依次为 θ₁, θ₂, θ₃

    返回:
        mastery_df: 包含 student_id 和六个属性列的 DataFrame
    """
    student_ids = [f'student_{i:03d}' for i in range(N_STUDENTS)]

    mastery = np.column_stack([
        theta[:, 0] > 0.0,        # memory
        theta[:, 0] > 0.5,        # comprehension
        theta[:, 1] > 0.0,        # application
        theta[:, 1] > 0.5,        # analysis
        theta[:, 2] > 0.0,        # evaluation
        theta[:, 2] > 0.5,        # creation
    ]).astype(int)

    return pd.DataFrame(
        mastery,
        columns=['memory', 'comprehension', 'application', 'analysis', 'evaluation', 'creation'],
        index=pd.Index(student_ids, name='student_id')
    ).reset_index()


def print_statistics(theta: np.ndarray, mastery_df: pd.DataFrame,
                     attempt: int) -> None:
    """打印 θ 统计信息和属性掌握情况

    参数:
        theta: 最终通过检验的 (100, 3) 数组
        mastery_df: 掌握向量 DataFrame
        attempt: 通过检验时的采样次数
    """
    means = theta.mean(axis=0)
    stds = theta.std(axis=0)
    mins = theta.min(axis=0)
    maxs = theta.max(axis=0)
    pos_ratios = (theta > 0).mean(axis=0)

    print(f"\n{'=' * 60}")
    print(f"  学生能力生成完毕")
    print(f"{'=' * 60}")
    print(f"  通过检验的采样次数: 第 {attempt} 次")
    print(f"  {'─' * 50}")

    dim_names = ['theta1 (记忆+理解)', 'theta2 (应用+分析)', 'theta3 (评价+创造)']
    for i in range(N_DIMS):
        print(f"  {dim_names[i]}:")
        print(f"    均值: {means[i]:+.4f}  | 标准差: {stds[i]:.4f}  "
              f"| 最小值: {mins[i]:+.4f}  | 最大值: {maxs[i]:+.4f}")
        print(f"    正数比例: {pos_ratios[i]:.2%}")
        print()

    # 属性掌握统计
    attr_names = ['memory', 'comprehension', 'application',
                  'analysis', 'evaluation', 'creation']
    attr_labels = ['记忆', '理解', '应用', '分析', '评价', '创造']
    print(f"  六大属性掌握情况:")
    for col, label in zip(attr_names, attr_labels):
        count = mastery_df[col].sum()
        pct = float(count) / N_STUDENTS * 100
        bar = '█' * (count // 2)
        print(f"    {label:6s}: {count:3d} 人 ({pct:4.1f}%)  {bar}")

    print(f"{'=' * 60}\n")


def save_outputs(theta_df: pd.DataFrame, mastery_df: pd.DataFrame,
                 theta_path: Path, mastery_path: Path) -> None:
    """将 θ 和掌握向量写入 CSV

    参数:
        theta_df: 包含 student_id, theta1, theta2, theta3 的 DataFrame
        mastery_df: 包含 student_id 和六个属性列的 DataFrame
        theta_path: theta CSV 输出路径
        mastery_path: mastery CSV 输出路径
    """
    theta_path.parent.mkdir(parents=True, exist_ok=True)
    theta_df.to_csv(theta_path, index=False, encoding='utf-8')
    mastery_df.to_csv(mastery_path, index=False, encoding='utf-8')
    print(f"  [OK] 学生能力 theta -> {theta_path}")
    print(f"  [OK] 真实掌握向量 -> {mastery_path}")


def main():
    """主流程: 读取配置 → 采样 + 检验 → 映射 → 输出 → 统计"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=None, help='随机种子（覆盖配置文件）')
    args = parser.parse_args()

    project_root = get_project_root()

    # 输出目录
    output_dir = project_root / 'data' / 'processed'
    theta_path = output_dir / 'student_theta.csv'
    mastery_path = output_dir / 'student_mastery_true.csv'

    # 读取随机种子
    seed = args.seed if args.seed is not None else read_seed()
    rng = np.random.default_rng(seed)

    # 采样 + 重采样
    theta = None
    final_attempt = 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        theta = sample_students(rng)
        if validate_sample(theta):
            final_attempt = attempt
            break
        if attempt == 1:
            print("  首次采样未通过统计检验，开始重采样...")

    if theta is None:
        print(f"  [警告] 在 {MAX_ATTEMPTS} 次尝试内未通过检验，使用最后一次采样结果")
        final_attempt = MAX_ATTEMPTS

    # 映射为掌握向量
    mastery_df = map_to_mastery(theta)

    # 构建 theta DataFrame
    student_ids = [f'student_{i:03d}' for i in range(N_STUDENTS)]
    theta_df = pd.DataFrame(theta, columns=['theta1', 'theta2', 'theta3'])
    theta_df.insert(0, 'student_id', student_ids)

    # 保存
    save_outputs(theta_df, mastery_df, theta_path, mastery_path)

    # 打印统计
    print_statistics(theta, mastery_df, final_attempt)


if __name__ == '__main__':
    main()
