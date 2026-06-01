"""
Q矩阵校正闭环
=============
自动化: 诊断 → 修正 → 重训 → 对比

流程:
  1. 诊断：alignment_check → 找出偏差条目
  2. 修正：fix_soft_weights.py → 应用修正
  3. 备份原始模型输出CSV（用于对比）
  4. 重训模型 + 重跑 benchmark
  5. 对比修正前后 ACC/AUC
  6. 保存对比报告

用法:
  python experiments/correction_loop.py                  # 仅诊断 + 修正预览，恢复原始权重
  python experiments/correction_loop.py --retrain        # 完整闭环：修正 → 重训 wDINA → 对比
  python experiments/correction_loop.py --retrain --all-models  # 重训全部 4 模型
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# 训练脚本
MODEL_SCRIPTS = {
    'dina': 'cdm/dina.py',
    'gdina': 'cdm/gdina.py',
    'neural_cdm': 'cdm/neural_cdm.py',
    'wdina': 'cdm/wdina.py',
    'conf_neural_cdm': 'cdm/conf_neural_cdm.py',
}
MODEL_DISPLAY = {
    'dina': 'DINA', 'gdina': 'G-DINA', 'neural_cdm': 'NeuralCDM',
    'wdina': 'wDINA', 'conf_neural_cdm': 'Conf-NeuralCDM',
}
MODEL_OUTPUTS = {
    'dina': 'outputs/dina_mastery_prob.csv',
    'gdina': 'outputs/gdina_mastery_prob.csv',
    'neural_cdm': 'outputs/neuralcdm_mastery_prob.csv',
    'wdina': 'outputs/wdina_mastery_prob.csv',
    'conf_neural_cdm': 'outputs/conf_neuralcdm_mastery_prob.csv',
}
BENCHMARK_OUTPUT = 'outputs/model_comparison.csv'


def print_header(text):
    width = 62
    print()
    print("=" * width)
    print(f"  {text}")
    print("=" * width)


def main():
    parser = argparse.ArgumentParser(
        description="Q矩阵校正闭环",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--retrain", action="store_true",
                        help="完整闭环：修正 → 重训 wDINA → 对比")
    parser.add_argument("--all-models", action="store_true",
                        help="重训全部 4 个模型（需配合 --retrain）")
    args = parser.parse_args()

    orig_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_110.npy'
    backup_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_orig.npy'
    fixed_path = PROJECT_ROOT / 'outputs' / 'q_soft_weights_fixed.npy'

    if not orig_path.exists():
        print(f"  [NG] {orig_path} 不存在")
        sys.exit(1)

    print_header("Q 矩阵校正闭环")

    # ── Step 1: 备份原始权重 ──
    shutil.copy2(orig_path, backup_path)
    print(f"  [OK] 原始权重已备份 → {backup_path}")

    # ── Step 2: 诊断 + 修正（覆盖原文件） ──
    print_header("Step 1: 诊断 + 修正")
    fix_result = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / 'experiments' / 'fix_soft_weights.py'),
         '--apply', '--overwrite'],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True
    )
    print(fix_result.stdout)
    if fix_result.returncode != 0:
        print(f"  [NG] 修正失败: {fix_result.stderr}")
        shutil.copy2(backup_path, orig_path)
        sys.exit(1)

    if not args.retrain:
        shutil.copy2(backup_path, orig_path)
        print(f"  [OK] 已恢复原始软权重 → {orig_path}")
        print(f"\n  [OK] 校正闭环完成（预览模式）")
        print(f"  使用 --retrain 执行完整闭环")
        sys.exit(0)

    # ── Step 3: 备份原始模型输出，重训模型 ──
    models = ['wdina']
    if args.all_models:
        models = list(MODEL_SCRIPTS.keys())

    print_header("Step 2: 备份原始模型输出 + 重训")

    backup_dir = PROJECT_ROOT / 'outputs' / 'correction_backup'
    backup_dir.mkdir(parents=True, exist_ok=True)

    # 备份原始模型输出
    pre_outputs = {}
    for m in models:
        src = PROJECT_ROOT / MODEL_OUTPUTS[m]
        if src.exists():
            dst = backup_dir / f'{m}_pre.csv'
            shutil.copy2(src, dst)
            pre_outputs[m] = dst
            print(f"  [OK] 已备份 {m} → {dst}")

    # 备份原始 benchmark
    pre_bench_path = None
    bm_src = PROJECT_ROOT / BENCHMARK_OUTPUT
    if bm_src.exists():
        pre_bench_path = backup_dir / 'benchmark_pre.csv'
        shutil.copy2(bm_src, pre_bench_path)
        print(f"  [OK] 已备份 benchmark → {pre_bench_path}")

    # 重训模型
    for m in models:
        script = PROJECT_ROOT / MODEL_SCRIPTS[m]
        display = MODEL_DISPLAY[m]
        t0 = time.time()
        print(f"\n  训练 {display}...")
        r = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(PROJECT_ROOT), capture_output=True, text=True,
        )
        if r.returncode != 0:
            print(f"  [NG] {display} 训练失败: {r.stderr[:200]}")
        else:
            print(f"  [OK] {display} 完成 ({time.time()-t0:.0f}s)")

    # ── Step 4: 重跑 benchmark ──
    print_header("Step 3: 重跑 benchmark")
    subprocess.run(
        [sys.executable, str(PROJECT_ROOT / 'experiments' / 'benchmark.py')],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True,
    )
    print(f"  [OK] benchmark 完成")

    # ── Step 5: 对比 ──
    print_header("Step 4: 修正前后对比")

    changes = {}
    if pre_bench_path and bm_src.exists():
        pre_df = pd.read_csv(pre_bench_path)
        post_df = pd.read_csv(bm_src)

        pre_map = {str(row.iloc[0]): row for _, row in pre_df.iterrows()}
        post_map = {str(row.iloc[0]): row for _, row in post_df.iterrows()}

        print(f"  {'模型':<18s}  {'指标':<10s}  {'修正前':<10s}  {'修正后':<10s}  {'变化':<10s}")
        print("  " + "-" * 60)

        for m in models:
            display = MODEL_DISPLAY[m]
            if display in pre_map and display in post_map:
                for idx, name in [(7, '平均属性ACC'), (8, '预测ACC'), (9, 'AUC')]:
                    pre_val = float(pre_map[display].iloc[idx])
                    post_val = float(post_map[display].iloc[idx])
                    delta = post_val - pre_val
                    changes[f"{m}_{name}"] = round(delta, 4)
                    print(f"  {display:<18s}  {name:<10s}  {pre_val:<10.4f}  {post_val:<10.4f}  {delta:+.4f}")

    # 统计修改变量数
    n_fixed = fix_result.stdout.count('item_')

    report = {
        'n_fixed': n_fixed,
        'models_retrained': models,
        'changes': changes,
    }
    report_path = PROJECT_ROOT / 'outputs' / 'correction_comparison.json'
    json.dump(report, open(report_path, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f"\n  对比报告已保存 → {report_path}")

    # ── 完成 ──
    print(f"\n  [OK] 校正闭环完成")
    print(f"  修正后的软权重: {orig_path}（已永久替换）")
    print(f"  原始权重备份:   {backup_path}")
    print(f"  恢复方法: shutil.copy2('{backup_path}', '{orig_path}')")


if __name__ == '__main__':
    main()
