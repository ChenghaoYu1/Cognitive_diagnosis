"""
多随机种子验证脚本
==================
在 10 个不同随机种子下重复数据生成+模型训练+基准测试，
输出均值 ± 标准差，判断模型间差异是否统计显著。

用法:
  python experiments/multiseed_benchmark.py [--n-seeds 5] [--quick]
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEEDS = [42, 123, 456, 789, 1111, 2222, 3333, 4444, 5555, 6666]

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
MODEL_NAMES = ['DINA', 'G-DINA', 'NeuralCDM', 'wDINA', 'Conf-NeuralCDM']

# 需要注入种子的文件
SEED_FILES = {
    'response': PROJECT_ROOT / 'simulation' / 'response_generator.py',
    'neural_cdm': PROJECT_ROOT / 'cdm' / 'neural_cdm.py',
    'conf_neural_cdm': PROJECT_ROOT / 'cdm' / 'conf_neural_cdm.py',
}


def print_header(text):
    print(f"\n{'=' * 55}")
    print(f"  {text}")
    print(f"{'=' * 55}")


def patch_seed(filepath: Path, new_seed: int) -> Path:
    """将文件中的 RANDOM_SEED 替换为新值，返回备份路径"""
    backup = filepath.with_suffix(filepath.suffix + '.bak')
    shutil.copy2(str(filepath), str(backup))
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    content = re.sub(r'RANDOM_SEED\s*=\s*\d+', f'RANDOM_SEED = {new_seed}', content)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    return backup


def restore_file(filepath: Path, backup: Path):
    shutil.copy2(str(backup), str(filepath))
    backup.unlink()


def run_with_seed(seed: int, results_dir: Path) -> dict:
    """在指定种子下运行完整 pipeline"""
    print_header(f"种子 {seed}")

    # 1. 生成学生数据
    t0 = time.time()
    subprocess.run(
        [sys.executable, 'simulation/student_generator.py', '--seed', str(seed)],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    print(f"  [OK] student_generator ({time.time()-t0:.1f}s)")

    # 2. 为各模型文件打种子补丁
    backups = {}
    for name, fpath in SEED_FILES.items():
        backups[name] = patch_seed(fpath, seed)

    # 3. 生成作答矩阵
    t0 = time.time()
    subprocess.run(
        [sys.executable, 'simulation/response_generator.py', '--seed', str(seed)],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    print(f"  [OK] response_generator ({time.time()-t0:.1f}s)")

    # 4. 训练 5 个模型
    model_scripts = [
        ('cdm/dina.py', 'DINA'),
        ('cdm/gdina.py', 'G-DINA'),
        ('cdm/wdina.py', 'wDINA'),
        ('cdm/neural_cdm.py', 'NeuralCDM'),
        ('cdm/conf_neural_cdm.py', 'Conf-NeuralCDM'),
    ]
    for script, name in model_scripts:
        t0 = time.time()
        subprocess.run(
            [sys.executable, script],
            cwd=str(PROJECT_ROOT), check=True, capture_output=True)
        print(f"  [OK] {name} ({time.time()-t0:.1f}s)")

    # 5. 恢复种子
    for name, fpath in SEED_FILES.items():
        restore_file(fpath, backups[name])

    # 6. 跑 benchmark
    t0 = time.time()
    subprocess.run(
        [sys.executable, 'experiments/benchmark.py'],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    print(f"  [OK] benchmark ({time.time()-t0:.1f}s)")

    # 7. 读取结果
    result = {}
    csv_path = PROJECT_ROOT / 'outputs' / 'model_comparison.csv'
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            model = row['模型']
            result[model] = {
                'avg_attr': row['平均属性'],
                'pred_acc': row['预测ACC'],
                'auc': row['AUC'],
            }
        # 详细属性准确率
        for _, row in df.iterrows():
            model = row['模型']
            attr_acc = {a: row[a] for a in ATTR_NAMES}
            result[model]['attr_acc'] = attr_acc

    # 8. 保存此种子结果
    seed_file = results_dir / f'seed_{seed}.csv'
    if csv_path.exists():
        shutil.copy2(str(csv_path), str(seed_file))

    return result


def run_model_seed_only(results_dir: Path) -> list:
    """固定数据种子 42，只变动模型训练种子（NeuralCDM/Conf-NeuralCDM）

    DINA/wDINA 的 EM 是确定性的，不受种子影响。
    本模式只观察神经网络模型的随机初始化方差。
    """
    DATA_SEED = 42
    MODEL_SEEDS = [100, 200, 300, 400, 500]

    print_header("模型种子变化模式")
    print(f"  数据种子固定为 {DATA_SEED}")
    print(f"  模型种子: {MODEL_SEEDS}")

    # 1. 生成数据（一次）
    subprocess.run(
        [sys.executable, 'simulation/student_generator.py', '--seed', str(DATA_SEED)],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    subprocess.run(
        [sys.executable, 'simulation/response_generator.py', '--seed', str(DATA_SEED)],
        cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    print(f"  [OK] 数据生成 (seed={DATA_SEED})")

    # 2. 跑 DINA/G-DINA/wDINA（一次，确定性的）
    subprocess.run([sys.executable, 'cdm/dina.py'], cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    subprocess.run([sys.executable, 'cdm/gdina.py'], cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    subprocess.run([sys.executable, 'cdm/wdina.py'], cwd=str(PROJECT_ROOT), check=True, capture_output=True)
    print("  [OK] DINA/G-DINA/wDINA 训练完成（确定性）")

    # 3. 对每个模型种子训练 NeuralCDM/Conf-NeuralCDM
    all_results = []
    for seed in MODEL_SEEDS:
        t0 = time.time()
        # 只给 neural 模型文件打补丁
        backups = {
            'neural_cdm': patch_seed(PROJECT_ROOT / 'cdm' / 'neural_cdm.py', seed),
            'conf_neural_cdm': patch_seed(PROJECT_ROOT / 'cdm' / 'conf_neural_cdm.py', seed),
        }

        subprocess.run([sys.executable, 'cdm/neural_cdm.py'], cwd=str(PROJECT_ROOT), check=True, capture_output=True)
        subprocess.run([sys.executable, 'cdm/conf_neural_cdm.py'], cwd=str(PROJECT_ROOT), check=True, capture_output=True)

        for name, fpath in [('neural_cdm', PROJECT_ROOT / 'cdm' / 'neural_cdm.py'),
                            ('conf_neural_cdm', PROJECT_ROOT / 'cdm' / 'conf_neural_cdm.py')]:
            restore_file(fpath, backups[name])

        # 跑 benchmark
        subprocess.run([sys.executable, 'experiments/benchmark.py'], cwd=str(PROJECT_ROOT), check=True, capture_output=True)

        # 读取结果
        csv_path = PROJECT_ROOT / 'outputs' / 'model_comparison.csv'
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            result = {'seed': seed}
            for _, row in df.iterrows():
                model = row['模型']
                result[model] = {
                    'avg_attr': row.get('平均属性', None),
                    'pred_acc': row.get('预测ACC', None),
                    'auc': row.get('AUC', None),
                }
            all_results.append(result)
            shutil.copy2(str(csv_path), str(results_dir / f'model_seed_{seed}.csv'))
            print(f"  [OK] 模型种子 {seed} ({time.time()-t0:.1f}s)")

    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-seeds', type=int, default=5,
                        help='使用的种子数（默认 5）')
    parser.add_argument('--model-seed-only', action='store_true',
                        help='固定数据种子，只变动模型训练种子（观察 SGD 随机性方差）')
    args = parser.parse_args()

    results_dir = PROJECT_ROOT / 'outputs' / 'multiseed_results'
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.model_seed_only:
        all_results = run_model_seed_only(results_dir)
    else:
        selected_seeds = SEEDS[:args.n_seeds]

        print("=" * 55)
        print("  多随机种子验证")
        print(f"  种子列表: {selected_seeds}")
        print("=" * 55)

        # 收集每个种子的结果
        all_results = []
        for seed in selected_seeds:
            try:
                result = run_with_seed(seed, results_dir)
                result['seed'] = seed
                all_results.append(result)
            except Exception as e:
                print(f"  [NG] 种子 {seed} 失败: {e}")
                continue

    if not all_results:
        print("  [ERROR] 所有种子均失败")
        sys.exit(1)

    # ── 汇总 ──
    print_header("汇总结果")

    # 构建 DataFrame: seed × model × 指标
    rows = []
    for res in all_results:
        seed = res['seed']
        for model in MODEL_NAMES:
            if model in res:
                m = res[model]
                rows.append({
                    'seed': seed,
                    'model': model,
                    'avg_attr': m['avg_attr'],
                    'pred_acc': m['pred_acc'],
                    'auc': m['auc'],
                    **{f'attr_{a}': m.get('attr_acc', {}).get(a, None) for a in ATTR_NAMES},
                })

    df = pd.DataFrame(rows)

    # 按模型计算 均值 ± 标准差
    print(f"\n  {'模型':<14s}  {'平均属性(mean)':<14s}  {'平均属性(std)':<14s}  {'预测ACC(mean)':<14s}  {'预测ACC(std)':<14s}  {'AUC(mean)':<10s}  {'AUC(std)':<10s}")
    print("  " + "-" * 76)
    summary = {}
    for model in MODEL_NAMES:
        mdf = df[df['model'] == model]
        if mdf.empty:
            continue
        mean_attr = mdf['avg_attr'].mean()
        std_attr = mdf['avg_attr'].std()
        mean_pred = mdf['pred_acc'].mean()
        std_pred = mdf['pred_acc'].std()
        mean_auc = mdf['auc'].mean()
        std_auc = mdf['auc'].std()
        summary[model] = {
            'avg_attr': f'{mean_attr:.4f} ± {std_attr:.4f}',
            'pred_acc': f'{mean_pred:.4f} ± {std_pred:.4f}',
            'auc': f'{mean_auc:.4f} ± {std_auc:.4f}',
            'avg_attr_mean': mean_attr,
            'avg_attr_std': std_attr,
            'pred_acc_mean': mean_pred,
            'pred_acc_std': std_pred,
        }
        print(f"  {model:<14s}  {mean_attr:<14.4f}  {std_attr:<14.4f}  {mean_pred:<14.4f}  {std_pred:<14.4f}  {mean_auc:<10.4f}  {std_auc:<10.4f}")

    # 模型间差异显著性判断
    print(f"\n  {'模型对比':<24s}  {'平均属性差异':<14s}  {'在1σ内?':<10s}")
    print("  " + "-" * 48)
    model_list = list(summary.keys())
    for i in range(len(model_list)):
        for j in range(i + 1, len(model_list)):
            m1, m2 = model_list[i], model_list[j]
            diff = abs(summary[m1]['avg_attr_mean'] - summary[m2]['avg_attr_mean'])
            combined_std = np.sqrt(summary[m1]['avg_attr_std']**2 + summary[m2]['avg_attr_std']**2)
            within_1sigma = diff <= combined_std
            flag = "显著差异" if not within_1sigma else "无显著差异(区间重叠)"
            print(f"  {m1} vs {m2:<10s}  {diff:<14.4f}  {flag}")

    # 保存汇总
    summary_rows = []
    for model, vals in summary.items():
        summary_rows.append({
            'model': model,
            'avg_attr': vals['avg_attr'],
            'pred_acc': vals['pred_acc'],
            'auc': vals['auc'],
        })
    df_summary = pd.DataFrame(summary_rows)
    summary_csv = results_dir / 'multiseed_summary.csv'
    df_summary.to_csv(summary_csv, index=False, encoding='utf-8-sig')
    print(f"\n  [OK] 汇总已保存 → {summary_csv}")

    # 保存原始数据
    raw_csv = results_dir / 'multiseed_raw.csv'
    df.to_csv(raw_csv, index=False, encoding='utf-8-sig')
    print(f"  [OK] 明细已保存 → {raw_csv}")

    n_total = all_results[-1].get('seed', 0) if all_results else 0
    mode_tag = " (模型种子模式)" if args.model_seed_only else ""
    print(f"\n{'=' * 55}")
    print(f"  完毕{mode_tag} (种子数: {len(all_results)})")
    print(f"{'=' * 55}")


if __name__ == '__main__':
    main()
