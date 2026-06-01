"""
IRT 参数响应标定模块（保护 LLM 比例版）
==========================================
核心原则：LLM 软权重决定的 a1:a2:a3 比例关系绝对不能改变
可优化：区分度缩放因子 a_total、难度 b、猜测参数 c

输入:
  data/processed/item_params.csv            (初始参数，来自 mirt_params.py)
  data/processed/student_theta.csv          (学生三维能力)
  data/processed/irt_responses_110.csv       (作答矩阵)

输出:
  data/processed/item_params.csv            (覆盖保存优化后的参数)
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
from typing import Tuple


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def neg_log_likelihood(params: np.ndarray, theta: np.ndarray,
                       responses: np.ndarray, ratios: np.ndarray) -> float:
    a_total, b, c = params
    
    if a_total <= 0 or c < 0 or c >= 1:
        return 1e10
    
    a1 = a_total * ratios[0]
    a2 = a_total * ratios[1]
    a3 = a_total * ratios[2]
    
    logit = a1 * theta[:, 0] + a2 * theta[:, 1] + a3 * theta[:, 2] - b
    
    P = c + (1 - c) / (1 + np.exp(-1.7 * logit))
    
    P = np.clip(P, 1e-10, 1 - 1e-10)
    
    ll = np.sum(responses * np.log(P) + (1 - responses) * np.log(1 - P))
    
    return -ll


def calibrate_single_item(
    theta: np.ndarray,
    responses: np.ndarray,
    a1_old: float, a2_old: float, a3_old: float,
    b_old: float, c_old: float
) -> Tuple[float, float, float, float, float, float, float]:
    sum_a = a1_old + a2_old + a3_old
    if sum_a < 0.01:
        ratio1 = ratio2 = ratio3 = 1.0 / 3.0
        a_total_old = 1.3
    else:
        ratio1 = a1_old / sum_a
        ratio2 = a2_old / sum_a
        ratio3 = a3_old / sum_a
        a_total_old = sum_a
    
    ratios = np.array([ratio1, ratio2, ratio3])
    
    x0 = np.array([a_total_old, b_old, c_old])
    
    bounds = [
        (0.5, 2.5),
        (-2.0, 2.0),
        (0.05, 0.35)
    ]
    
    try:
        result = minimize(
            neg_log_likelihood,
            x0,
            args=(theta, responses, ratios),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': 100, 'ftol': 1e-8}
        )
        
        a_total_new, b_new, c_new = result.x
        
        a_total_new = np.clip(a_total_new, 0.5, 2.5)
        b_new = np.clip(b_new, -2.0, 2.0)
        c_new = np.clip(c_new, 0.05, 0.35)
        
    except Exception:
        a_total_new, b_new, c_new = a_total_old, b_old, c_old
    
    if abs(b_new - b_old) > 1.0:
        b_new = b_old
    
    if abs(a_total_new - a_total_old) > 1.0:
        a_total_new = a_total_old
    
    a1_new = a_total_new * ratio1
    a2_new = a_total_new * ratio2
    a3_new = a_total_new * ratio3
    
    delta_a_total = a_total_new - a_total_old
    delta_b = b_new - b_old
    
    return a1_new, a2_new, a3_new, b_new, c_new, delta_a_total, delta_b


def main():
    print("=" * 60)
    print("IRT 参数响应标定（保护 LLM 比例）")
    print("=" * 60)
    
    root = get_project_root()
    
    params_path = root / 'data' / 'processed' / 'item_params.csv'
    backup_path = root / 'data' / 'processed' / 'item_params_backup.csv'
    theta_path = root / 'data' / 'processed' / 'student_theta.csv'
    response_path = root / 'data' / 'processed' / 'irt_responses_110.csv'
    
    if backup_path.exists():
        print("\n使用备份文件作为原始参数来源...")
        backup_df = pd.read_csv(backup_path)
    else:
        print("\n备份文件不存在，请先运行 mirt_params.py 生成初始参数")
        print(f"  运行: python simulation/mirt_params.py")
        return
    
    params_df = pd.read_csv(params_path)
    backup_items = set(backup_df['item_id'].tolist())
    
    print("\n正在加载数据...")
    theta_df = pd.read_csv(theta_path)
    response_df = pd.read_csv(response_path)
    
    theta = theta_df[['theta1', 'theta2', 'theta3']].values
    student_ids = theta_df['student_id'].tolist()
    item_ids = params_df['item_id'].tolist()
    
    response_df_indexed = response_df.set_index('student_id')
    
    print(f"  学生数: {len(student_ids)}")
    print(f"  备份题目数: {len(backup_items)}")
    print(f"  总题目数: {len(params_df)}")
    
    print("\n开始校准...")
    print("-" * 60)
    
    results = []
    changes_a = []
    changes_b = []
    
    for idx, row in params_df.iterrows():
        item_id = row['item_id']
        
        if item_id not in backup_items:
            results.append({
                'item_id': item_id,
                'a1': row['a1'], 'a2': row['a2'], 'a3': row['a3'],
                'b': row['b'], 'c': row['c']
            })
            changes_a.append(0.0)
            changes_b.append(0.0)
            print(f"  [{idx+1:3d}/{len(params_df)}] {item_id[:30]:30s} (新增题目，跳过校准)")
            continue
        
        backup_row = backup_df[backup_df['item_id'] == item_id].iloc[0]
        a1_old = backup_row['a1']
        a2_old = backup_row['a2']
        a3_old = backup_row['a3']
        b_old = backup_row['b']
        c_old = backup_row['c']
        
        try:
            responses = response_df_indexed[item_id].values.astype(int)
        except KeyError:
            print(f"  [警告] {item_id} 不在作答矩阵中，跳过")
            results.append({
                'item_id': item_id,
                'a1': a1_old, 'a2': a2_old, 'a3': a3_old,
                'b': b_old, 'c': c_old
            })
            changes_a.append(0.0)
            changes_b.append(0.0)
            continue
        
        a1_new, a2_new, a3_new, b_new, c_new, delta_a, delta_b = calibrate_single_item(
            theta, responses,
            a1_old, a2_old, a3_old, b_old, c_old
        )
        
        results.append({
            'item_id': item_id,
            'a1': round(a1_new, 4),
            'a2': round(a2_new, 4),
            'a3': round(a3_new, 4),
            'b': round(b_new, 4),
            'c': round(c_new, 4)
        })
        
        changes_a.append(delta_a)
        changes_b.append(delta_b)
        
        sum_a_old = a1_old + a2_old + a3_old
        a_total_old = sum_a_old if sum_a_old > 0.01 else 1.3
        sum_a_new = a1_new + a2_new + a3_new
        a_total_new = sum_a_new
        print(f"  [{idx+1:3d}/{len(params_df)}] {item_id[:30]:30s} "
              f"a_total: {a_total_old:.3f} -> {a_total_new:.3f}  "
              f"b: {b_old:.3f} -> {b_new:.3f}")
    
    print("-" * 60)
    
    result_df = pd.DataFrame(results)
    params_path.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(params_path, index=False, encoding='utf-8')
    print(f"\n已保存（覆盖）: {params_path}")
    
    changes_a = np.array(changes_a)
    changes_b = np.array(changes_b)
    
    print("\n" + "=" * 60)
    print("校准结果摘要")
    print("=" * 60)
    print(f"  平均 delta_a_total: {changes_a.mean():+.4f}")
    print(f"  平均 delta_b: {changes_b.mean():+.4f}")
    print(f"  |delta_b| > 0.5 的题目: {np.sum(np.abs(changes_b) > 0.5)} 道")
    print(f"  |delta_b| > 0.3 的题目: {np.sum(np.abs(changes_b) > 0.3)} 道")
    print(f"  |delta_a_total| > 0.3 的题目: {np.sum(np.abs(changes_a) > 0.3)} 道")
    
    print("\n难度 b 变化最大的 5 道题:")
    abs_b = np.abs(changes_b)
    top_indices = np.argsort(abs_b)[-5:][::-1]
    for i in top_indices:
        item_id = results[i]['item_id']
        print(f"  {item_id[:35]:35s} delta_b = {changes_b[i]:+.3f}")
    
    print("\n区分度 a_total 变化最大的 5 道题:")
    abs_a = np.abs(changes_a)
    top_indices_a = np.argsort(abs_a)[-5:][::-1]
    for i in top_indices_a:
        item_id = results[i]['item_id']
        print(f"  {item_id[:35]:35s} delta_a_total = {changes_a[i]:+.3f}")
    
    print("\n" + "=" * 60)
    print("校准完成")
    print("=" * 60)


if __name__ == '__main__':
    main()
