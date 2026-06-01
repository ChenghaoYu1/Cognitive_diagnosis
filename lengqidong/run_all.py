"""
一键复现脚本 — 按顺序执行从数据准备到最终可视化的所有步骤
===========================================================
用法:
  python run_all.py                    # 完整运行（跳过已有步骤）
  python run_all.py --force            # 强制全部重新运行
  python run_all.py --skip-llm         # 跳过 LLM 调用步骤
  python run_all.py --no-stop          # 出错继续（不推荐）
  python run_all.py --force --skip-llm

阶段:
  0: 环境检查
  1: 数据准备（item_preprocessor → student_generator → q_matrix/builder
     → mirt_params → response_generator(初版) → calibrate_irt_params
     → response_generator(最终版) → data_quality_check）
  2: 模型训练（DINA → G-DINA → NeuralCDM → wDINA → Conf-NeuralCDM）
  3: 实验评估（benchmark → theta_recovery → ablation → noise
     → cold_start → mastery_recovery → interpretability）
  4: 报告与可视化（generator → visualizer）
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent

# ──────────────────────────────────────────────
# 步骤定义（name, script_relpath, output_files, is_llm_step, args）
# ──────────────────────────────────────────────
# 每个步骤包含:
#   name      — 步骤名称（打印用）
#   script    — 脚本相对于项目根目录的路径
#   outputs   — 该步骤生成的主输出文件（用于跳过检查）
#   llm       — 是否需要 LLM API 调用
#   args      — 命令行参数列表（可选）

PHASE1_STEPS = [
    ("1.1 题目预处理", "simulation/item_preprocessor.py",
     ["data/raw/items_110.jsonl"], False, None),

    ("1.2 学生生成", "simulation/student_generator.py",
     ["data/processed/student_theta.csv",
      "data/processed/student_mastery_true.csv"], False, None),

    ("1.3 Q 矩阵构建", "simulation/q_matrix/builder.py",
     ["outputs/q_matrix_110.npy",
      "outputs/q_soft_weights_110.npy",
      "outputs/q_conf_110.npy"], True, None),

    ("1.4 MIRT 参数生成", "simulation/mirt_params.py",
     ["data/processed/item_params.csv"], False, None),

    ("1.5 作答生成(初版)", "simulation/response_generator.py",
     ["data/processed/irt_responses_110_v1.csv"], False, ["--v1"]),

    ("1.6 IRT 参数校准", "simulation/calibrate_irt_params.py",
     ["data/processed/item_params_calibrated.csv"], False, None),

    ("1.7 作答生成(最终版)", "simulation/response_generator.py",
     ["data/processed/irt_responses_110.csv"], False, ["--calibrated"]),

    ("1.8 数据质量校验", "simulation/data_quality_check.py",
     ["outputs/data_quality_report.json"], False, None),
]

PHASE2_STEPS = [
    ("2.1 DINA 训练", "cdm/dina.py",
     ["outputs/dina_mastery_prob.csv"], False, None),
    ("2.2 G-DINA 训练", "cdm/gdina.py",
     ["outputs/gdina_mastery_prob.csv"], False, None),
    ("2.3 NeuralCDM 训练", "cdm/neural_cdm.py",
     ["outputs/neuralcdm_mastery_prob.csv"], False, None),
    ("2.4 wDINA 训练", "cdm/wdina.py",
     ["outputs/wdina_mastery_prob.csv"], False, None),
    ("2.5 Conf-NeuralCDM 训练", "cdm/conf_neural_cdm.py",
     ["outputs/conf_neuralcdm_mastery_prob.csv"], False, None),
    ("2.6 个人Q矩阵推断与融合", "cdm/personal_q_matrix.py",
     ["outputs/fused_q_matrix_binary.npy"], False, None),
]

PHASE3_STEPS = [
    ("3.1 五模型对比", "experiments/benchmark.py",
     ["outputs/model_comparison.csv"], False, None),
    ("3.2 θ 恢复实验", "experiments/theta_recovery.py",
     ["outputs/theta_recovery.csv"], False, None),
    ("3.3 消融实验", "experiments/ablation.py",
     ["outputs/ablation_results.csv"], False, None),
    ("3.4 噪声鲁棒性", "experiments/noise.py",
     ["outputs/noise_robustness.csv"], False, None),
    ("3.5 冷启动实验", "experiments/cold_start.py",
     ["outputs/cold_start_new_items.csv"], False, None),
    ("3.6 掌握恢复对比", "experiments/mastery_recovery.py",
     ["outputs/mastery_recovery_summary.csv"], False, None),
    ("3.7 可解释性评估", "experiments/interpretability_eval.py",
     ["outputs/interpretability_results.json"], False, None),
]

PHASE4_STEPS = [
    ("4.1 诊断报告生成", "report/generator.py",
     ["outputs/reports/diagnosis_summary.csv"], True, None),
    ("4.2 补充图表", "report/visualizer.py",
     ["outputs/figures/student_heatmap.png",
      "outputs/figures/item_heatmap.png"], False, None),
]


# ──────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────

def _resolve(path: str) -> Path:
    return _PROJECT_ROOT / path


def all_exist(files: list) -> bool:
    """检查一组文件是否全部存在."""
    return all(_resolve(f).exists() for f in files)


def print_header(text: str):
    """打印带分隔线的标题."""
    width = 62
    print()
    print("=" * width)
    print(f"  {text}")
    print("=" * width)


def print_result(step_name: str, status: str, elapsed: float, detail: str = ""):
    """打印步骤执行结果."""
    status_icon = {"成功": "[OK]", "跳过": "->", "失败": "[NG]", "警告": "[!]"}.get(status, "?")
    msg = f"  [{status_icon}] {step_name:<20s}  {status:<4s}  ({elapsed:.1f}s)"
    if detail:
        msg += f"  {detail}"
    print(msg)


# ──────────────────────────────────────────────
# 环境检查
# ──────────────────────────────────────────────

def check_environment() -> bool:
    """检查 Python 版本和必需库，全部通过返回 True."""
    print_header("阶段 0: 环境检查")

    ok = True

    # Python 版本
    pyver = sys.version_info
    if pyver.major >= 3 and pyver.minor >= 8:
        print(f"  [OK] Python {pyver.major}.{pyver.minor}.{pyver.micro} (>=3.8)")
    else:
        print(f"  [NG] Python {pyver.major}.{pyver.minor}.{pyver.micro} (<3.8)")
        ok = False

    # 检查必需库
    required_pkgs = [
        ("numpy", "np"),
        ("pandas", "pd"),
        ("torch", "torch"),
        ("matplotlib", "matplotlib"),
        ("scipy", "scipy"),
        ("httpx", "httpx"),
    ]
    optional_pkgs = [
        ("tqdm", "tqdm"),
    ]
    for pkg_name, _ in required_pkgs:
        try:
            __import__(pkg_name)
            print(f"  [OK] {pkg_name}")
        except ImportError:
            print(f"  [NG] {pkg_name} -- 请运行 pip install {pkg_name}")
            ok = False
    for pkg_name, _ in optional_pkgs:
        try:
            __import__(pkg_name)
            print(f"  [OK] {pkg_name}")
        except ImportError:
            print(f"  [!] {pkg_name} -- 可选，未安装不影响核心流程")

    # 警告：配置文件检查
    yaml_path = _PROJECT_ROOT / "configs" / "default.yaml"
    if not yaml_path.exists():
        print(f"  [!] configs/default.yaml 不存在（将使用默认值）")

    if not ok:
        print("\n  环境检查未通过，请安装缺失的库后重试。")
    else:
        print("\n  [OK] 环境检查通过")

    return ok


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="lengqidong 一键复现脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--force", action="store_true",
                        help="强制重新执行所有步骤（即使输出已存在）")
    parser.add_argument("--skip-llm", action="store_true",
                        help="跳过需要 LLM API 的步骤（Q 矩阵构建、报告生成）")
    parser.add_argument("--no-stop", action="store_true",
                        help="出错后记录日志并继续执行后续步骤（默认停止）")
    args = parser.parse_args()

    stop_on_error = not args.no_stop

    print("=" * 62)
    print("  lengqidong — 认知诊断系统一键复现")
    print("=" * 62)
    if args.force:
        print("  模式: --force (强制重跑所有)")
    if args.skip_llm:
        print("  模式: --skip-llm (跳过 LLM 步骤)")
    if args.no_stop:
        print("  模式: --no-stop (出错继续)")
    print()

    # —— 0. 环境检查 ——
    if not check_environment():
        sys.exit(1)

    # —— 1~4 各阶段 ——
    all_phases = [
        ("阶段 1: 数据准备", PHASE1_STEPS),
        ("阶段 2: 模型训练", PHASE2_STEPS),
        ("阶段 3: 实验评估", PHASE3_STEPS),
        ("阶段 4: 报告与可视化", PHASE4_STEPS),
    ]

    total_ok = 0
    total_skip = 0
    total_fail = 0

    for phase_title, steps in all_phases:
        print_header(phase_title)
        for step in steps:
            if len(step) == 5:
                name, script, outputs, is_llm, cmd_args = step
            else:
                name, script, outputs, is_llm = step
                cmd_args = None
            
            t0 = time.time()
            output_exists = not args.force and all_exist(outputs)

            if output_exists:
                print(f"  → 输出文件已存在，跳过")
                print_result(name, "跳过", time.time() - t0)
                total_skip += 1
                continue

            if is_llm and args.skip_llm:
                print(f"  → --skip-llm 已指定，跳过")
                print_result(name, "跳过", time.time() - t0, "skip-llm")
                total_skip += 1
                continue

            script_path = _resolve(script)
            try:
                cmd = [sys.executable, str(script_path)]
                if cmd_args:
                    cmd.extend(cmd_args)
                subprocess.run(
                    cmd,
                    cwd=str(_PROJECT_ROOT), check=True,
                )
                elapsed = time.time() - t0
                if all_exist(outputs):
                    print_result(name, "成功", elapsed)
                else:
                    print_result(name, "警告", elapsed,
                                 "输出文件未完全生成")
                total_ok += 1
            except subprocess.CalledProcessError as e:
                elapsed = time.time() - t0
                print_result(name, "失败", elapsed,
                             f"返回码 {e.returncode}")
                total_fail += 1
                if stop_on_error:
                    print("\n  遇到错误，停止执行（使用 --no-stop 可继续）")
                    break
            except Exception as e:
                elapsed = time.time() - t0
                print_result(name, "失败", elapsed, str(e))
                total_fail += 1
                if stop_on_error:
                    break
        else:
            continue
        break  # 内层 break 时跳出外层循环

    # 总结
    total = total_ok + total_fail + total_skip
    print()
    print("=" * 62)
    print(f"  执行完毕: 成功 {total_ok}, 跳过 {total_skip}, 失败 {total_fail}")
    print("=" * 62)

    if total_fail > 0:
        sys.exit(1)


if __name__ == '__main__':
    main()
