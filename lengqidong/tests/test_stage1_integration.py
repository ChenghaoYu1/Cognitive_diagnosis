"""
阶段 1 集成测试
加载 Q 矩阵 → 生成作答矩阵 → DINA 训练 → NeuralCDM 训练 → 对比评估
"""
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from simulation.q_matrix.builder import build_q_matrix, BLOOM_ATTRS
from cdm.dina import DINA
from cdm.neural_cdm import NeuralCDM
import torch


def load_student_knowledge(student_ids):
    """加载学生真实掌握度，统一对齐到 K 维"""
    ks_list = []
    for sid in student_ids:
        path = f"students/user_{sid:03d}_live.json"
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        ks = data["diagnosedProfile"]["knowledgeState"]
        arr = np.array([v["masteryLevel"] for v in ks.values()], dtype=float)
        ks_list.append(arr)
    return ks_list


def pad_to_k(vec_list, K):
    """将变长掌握度向量补齐/截断到 K 维"""
    out = np.zeros((len(vec_list), K), dtype=float)
    for i, v in enumerate(vec_list):
        if len(v) >= K:
            out[i] = v[:K]
        else:
            out[i, :len(v)] = v
            out[i, len(v):] = 0.5  # 缺失属性取中值
    return out


if __name__ == "__main__":
    N_STUDENTS = 20
    N_ITEMS = 30
    K = 6
    np.random.seed(42)

    print("=" * 60)
    print("阶段 1 集成测试")
    print("=" * 60)

    # 1. 构建 / 加载 Q 矩阵
    q_path = "outputs/q_matrix.npy"
    if os.path.exists(q_path):
        q_matrix = np.load(q_path)
        if q_matrix.shape[0] < N_ITEMS:
            print(f"Q 矩阵仅 {q_matrix.shape[0]} 题，重新构建 {N_ITEMS} 题")
            q_matrix = None

    if q_matrix is None:
        with open("exercises.json", encoding="utf-8") as f:
            questions = json.load(f)[:N_ITEMS]
        print(f"构建 Q 矩阵 ({N_ITEMS} 题, {K} 属性)...")
        q_matrix, q_conf = build_q_matrix(questions, use_llm=False)
        np.save("outputs/q_matrix.npy", q_matrix)
    else:
        print(f"加载 Q 矩阵: {q_matrix.shape}")

    print(f"Q 矩阵各属性题数: {np.sum(q_matrix, axis=0)}")
    print()

    # 2. 加载学生知识状态
    print(f"加载前 {N_STUDENTS} 名学生...")
    student_ids = list(range(1, N_STUDENTS + 1))
    ks_raw = load_student_knowledge(student_ids)
    true_mastery = pad_to_k(ks_raw, K)            # (M, K)
    true_binary = (true_mastery > 0.5).astype(int)  # (M, K)

    # 3. 加载题目 & 生成作答
    with open("exercises.json", encoding="utf-8") as f:
        questions = json.load(f)[:N_ITEMS]

    # 为题目补充 IRT 参数（从 item_bank 或随机生成）
    try:
        with open("item_bank.json", encoding="utf-8") as f:
            bank = json.load(f)
        bank_map = {b["id"]: b for b in bank}
    except FileNotFoundError:
        bank_map = {}

    for q in questions:
        bid = bank_map.get(q["id"], {})
        q["a"] = bid.get("a", 1.0)
        q["b"] = bid.get("b", 0.0)
        q["c"] = bid.get("c", 0.2)

    # 加载学生（live 文件，为 generate_response_matrix 提供 diagnosedProfile）
    students = []
    for sid in student_ids:
        with open(f"students/user_{sid:03d}_live.json", encoding="utf-8") as f:
            students.append(json.load(f))

    print(f"生成作答矩阵 ({N_STUDENTS} 学生 × {N_ITEMS} 题)...")
    # 使用随机作答矩阵作为占位（后续由仿真管线替代）
    R = np.random.choice([0, 1], size=(N_STUDENTS, N_ITEMS))
    print(f"作答矩阵形状: {R.shape}, 正确率: {R.mean():.3f}")
    print()

    # 4. DINA 训练
    print("-" * 60)
    print("DINA 模型训练...")
    dina = DINA(q_matrix)
    dina.fit(R)
    dina_alpha = dina.alpha  # (M, K) 0/1
    dina_acc = np.mean(dina_alpha == true_binary)
    print(f"  slip: {np.round(dina.slip, 3)}")
    print(f"  guess: {np.round(dina.guess, 3)}")
    print(f"  alpha shape: {dina_alpha.shape}")

    # 5. NeuralCDM 训练
    print("-" * 60)
    print("NeuralCDM 模型训练...")
    model = NeuralCDM(n_students=N_STUDENTS, n_items=N_ITEMS, n_attrs=K)
    model.q_matrix = torch.from_numpy(q_matrix).float()
    model.fit(torch.from_numpy(R), epochs=100, lr=0.01)

    with torch.no_grad():
        ncdm_mastery = model.get_mastery().numpy()  # (M, K)

    # 6. 对比评估
    print("=" * 60)
    print("对比评估")
    print("=" * 60)

    # DINA: 0/1 → 准确率
    dina_attr_acc = np.mean(dina_alpha == true_binary)
    dina_stu_acc = np.mean(np.all(dina_alpha == true_binary, axis=1))

    # NeuralCDM: 连续 → MAE
    ncdm_mae = np.mean(np.abs(ncdm_mastery - true_mastery))
    ncdm_mae_per_attr = np.mean(np.abs(ncdm_mastery - true_mastery), axis=0)

    print(f"\n{'指标':<25} {'DINA':<15} {'NeuralCDM':<15}")
    print("-" * 55)
    print(f"{'属性准确率 / MAE':<25} {dina_attr_acc:<15.4f} {ncdm_mae:<15.4f}")
    print(f"{'学生全匹配准确率':<25} {dina_stu_acc:<15.4f} {'—':<15}")

    print(f"\n各属性对比:")
    for j, attr in enumerate(BLOOM_ATTRS):
        dina_j = np.mean(dina_alpha[:, j] == true_binary[:, j])
        ncdm_j = np.mean(np.abs(ncdm_mastery[:, j] - true_mastery[:, j]))
        print(f"  {attr:<12s}  DINA acc={dina_j:.3f}  NCDM MAE={ncdm_j:.3f}")

    print(f"\n真实掌握度 (前 3 学生):\n{np.round(true_mastery[:3], 3)}")
    print(f"\nDINA 估计 (前 3 学生):\n{dina_alpha[:3]}")
    print(f"\nNeuralCDM 估计 (前 3 学生):\n{np.round(ncdm_mastery[:3], 3)}")
    print("=" * 60)
