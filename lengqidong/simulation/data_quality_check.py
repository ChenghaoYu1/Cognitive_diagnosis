"""
数据质量校验模块
================
对最终版作答矩阵进行质量校验，生成校验报告
输入:
  data/processed/irt_responses_110.csv      （最终版作答矩阵）
  data/processed/student_theta.csv         （学生能力）
  data/processed/item_params_calibrated.csv （校准后参数）
输出:
  outputs/data_quality_report.json         （校验报告）
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import pearsonr


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def check_data_quality() -> dict:
    """执行数据质量校验"""
    root = get_project_root()
    
    theta_df = pd.read_csv(root / 'data' / 'processed' / 'student_theta.csv')
    response_df = pd.read_csv(root / 'data' / 'processed' / 'irt_responses_110.csv')
    
    calibrated_path = root / 'data' / 'processed' / 'item_params_calibrated.csv'
    if calibrated_path.exists():
        params_df = pd.read_csv(calibrated_path)
        params_source = 'calibrated'
    else:
        params_df = pd.read_csv(root / 'data' / 'processed' / 'item_params.csv')
        params_source = 'initial'
    
    theta = theta_df[['theta1', 'theta2', 'theta3']].values
    responses = response_df.drop(columns=['student_id']).values
    b_values = params_df['b'].values
    
    n_students, n_items = responses.shape
    
    item_correct_rates = responses.mean(axis=0)
    student_correct_rates = responses.mean(axis=1)
    overall_rate = responses.mean()
    
    theta_mean = theta.mean(axis=1)
    theta_corr, theta_p = pearsonr(theta_mean, student_correct_rates)
    b_corr, b_p = pearsonr(b_values, item_correct_rates)
    
    theta_groups = {
        'low': theta_mean < -0.5,
        'mid': (theta_mean >= -0.5) & (theta_mean <= 0.5),
        'high': theta_mean > 0.5
    }
    theta_group_rates = {}
    for group_name, mask in theta_groups.items():
        if mask.sum() > 0:
            theta_group_rates[group_name] = float(responses[mask].mean())
    
    difficulty_groups = {
        'easy': b_values < -0.5,
        'medium': (b_values >= -0.5) & (b_values <= 0.5),
        'hard': b_values > 0.5
    }
    difficulty_group_rates = {}
    for group_name, mask in difficulty_groups.items():
        if mask.sum() > 0:
            difficulty_group_rates[group_name] = float(responses[:, mask].mean())
    
    checks = {
        'correct_rate_in_range': 0.40 <= overall_rate <= 0.55,
        'theta_correlation_ok': theta_corr > 0.4,
        'b_correlation_ok': b_corr < -0.3,
        'theta_monotonic': (
            theta_group_rates.get('low', 0) < 
            theta_group_rates.get('mid', 0) < 
            theta_group_rates.get('high', 0)
        ),
        'difficulty_monotonic': (
            difficulty_group_rates.get('easy', 0) > 
            difficulty_group_rates.get('medium', 0) > 
            difficulty_group_rates.get('hard', 0)
        )
    }
    
    all_pass = all(checks.values())
    
    report = {
        'status': 'pass' if all_pass else 'fail',
        'params_source': params_source,
        'n_students': int(n_students),
        'n_items': int(n_items),
        'overall_correct_rate': round(float(overall_rate), 4),
        'theta_correlation': {
            'r': round(float(theta_corr), 4),
            'p': round(float(theta_p), 6),
            'pass': bool(checks['theta_correlation_ok'])
        },
        'b_correlation': {
            'r': round(float(b_corr), 4),
            'p': round(float(b_p), 6),
            'pass': bool(checks['b_correlation_ok'])
        },
        'theta_group_rates': theta_group_rates,
        'difficulty_group_rates': difficulty_group_rates,
        'checks': {k: bool(v) for k, v in checks.items()},
        'all_pass': bool(all_pass)
    }
    
    return report


def main():
    print("=" * 60)
    print("数据质量校验")
    print("=" * 60)
    
    root = get_project_root()
    
    print("\n正在校验最终版作答矩阵...")
    report = check_data_quality()
    
    output_path = root / 'outputs' / 'data_quality_report.json'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n已保存: {output_path}")
    
    print("\n" + "-" * 60)
    print("校验结果:")
    print(f"  学生数: {report['n_students']}")
    print(f"  题目数: {report['n_items']}")
    print(f"  参数来源: {report['params_source']}")
    print(f"  整体正确率: {report['overall_correct_rate']:.2%}")
    
    print("\n相关性校验:")
    theta_corr = report['theta_correlation']
    print(f"  能力-正确率: r = {theta_corr['r']:.4f} (p={theta_corr['p']:.2e}) [{'通过' if theta_corr['pass'] else '失败'}]")
    b_corr = report['b_correlation']
    print(f"  难度-正确率: r = {b_corr['r']:.4f} (p={b_corr['p']:.2e}) [{'通过' if b_corr['pass'] else '失败'}]")
    
    print("\n分组正确率:")
    print("  按能力分组:")
    for group, rate in report['theta_group_rates'].items():
        print(f"    {group}: {rate:.2%}")
    print("  按难度分组:")
    for group, rate in report['difficulty_group_rates'].items():
        print(f"    {group}: {rate:.2%}")
    
    print("\n各项检查:")
    for check_name, passed in report['checks'].items():
        status = '通过' if passed else '失败'
        print(f"  {check_name}: [{status}]")
    
    print("\n" + "-" * 60)
    final_status = '全部通过' if report['all_pass'] else '部分失败'
    print(f"最终状态: {final_status}")
    print("=" * 60)


if __name__ == '__main__':
    main()
