"""
诊断报告生成器
==============
调用 DeepSeek 为典型学生生成个性化认知诊断报告。

流程:
  1. select_representative_students()  — 从 100 人中选出 5 名代表性学生
  2. collect_student_data(sid)         — 收集该生作答、属性、能力数据
  3. build_prompt(student_data)        — 构造诊断 Prompt
  4. generate_report(sid)              — 调用 LLM 并保存 Markdown
  5. run_all()                         — 处理 5 名学生并输出汇总表
"""

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import settings

# ──────────────────────────────────────────────
# 路径
# ──────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
_OUTPUT_DIR = _ROOT / 'outputs' / 'reports'

_RESPONSES_PATH = _ROOT / 'data' / 'processed' / 'irt_responses_110.csv'
_THETA_PATH = _ROOT / 'data' / 'processed' / 'student_theta.csv'
_ITEMS_PATH = _ROOT / 'data' / 'raw' / 'items_110.jsonl'
_MASTERY_PROB_PATH = _ROOT / 'outputs' / 'conf_neuralcdm_mastery_prob.csv'
_MASTERY_BIN_PATH = _ROOT / 'outputs' / 'conf_neuralcdm_mastery_binary.csv'
_Q_MATRIX_PATH = _ROOT / 'outputs' / 'q_matrix_110.npy'
_LLM_PROCESSES_PATH = _ROOT / 'data' / 'processed' / 'llm_processes_110.json'

ATTR_NAMES = ['memory', 'comprehension', 'application',
              'analysis', 'evaluation', 'creation']
ATTR_LABELS = ['记忆', '理解', '应用', '分析', '评价', '创造']


# ──────────────────────────────────────────────
# LLMClient — DeepSeek 异步调用封装
# ──────────────────────────────────────────────

class LLMClient:
    """Async DeepSeek API client for diagnosis report generation."""

    def __init__(self, model: str = None, temperature: float = 0.7,
                 max_tokens: int = 1500, timeout: int = 180):
        self.model = model or settings.DIALOGUE_MODEL
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = httpx.AsyncClient(
            base_url=settings.SILICON_FLOW_BASE_URL,
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {settings.SILICON_FLOW_API_KEY}",
                "Content-Type": "application/json",
            },
        )

    async def generate(self, prompt: str) -> str:
        """Call DeepSeek chat completion, return response text."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        for attempt in range(settings.MAX_RETRY_ATTEMPTS):
            try:
                resp = await self._client.post("/chat/completions", json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["choices"][0]["message"]["content"]
                print(f"  API error {resp.status_code}, retry {attempt + 1}...")
            except httpx.TimeoutException:
                print(f"  Timeout, retry {attempt + 1}...")
            await asyncio.sleep(2)
        raise RuntimeError("LLMClient: all retries exhausted")

    async def close(self):
        await self._client.aclose()


# ──────────────────────────────────────────────
# 数据加载（全局缓存）
# ──────────────────────────────────────────────

def _load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _load_items() -> dict:
    """Return {item_id: dict} for all items."""
    items = {}
    with open(_ITEMS_PATH, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                items[obj['id']] = obj
    return items


def _load_q_matrix() -> np.ndarray:
    return np.load(_Q_MATRIX_PATH)


def _load_llm_processes() -> dict:
    """Return {student_id: [step_dict, ...]} or empty dict if file missing."""
    if _LLM_PROCESSES_PATH.exists():
        with open(_LLM_PROCESSES_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {}


# ──────────────────────────────────────────────
# 学生选取
# ──────────────────────────────────────────────

def _mask_sids() -> tuple:
    """Load and return (student_ids_array, theta_df, resp_df, mastery_bin_df)."""
    theta_df = _load_csv(_THETA_PATH)
    resp_df = _load_csv(_RESPONSES_PATH)
    mastery_bin_df = _load_csv(_MASTERY_BIN_PATH)
    sids = theta_df['student_id'].values
    return sids, theta_df, resp_df, mastery_bin_df


def select_representative_students() -> list[tuple[str, str]]:
    """Return list of (student_id, reason) for 5 representative students.

    Strategy:
      S1 — highest ability, accuracy > 75%
      S2 — theta_mean in (0, 0.5), accuracy 55%-65%
      S3 — theta_mean in (-0.5, 0), accuracy 40%-55%
      S4 — lowest ability, accuracy < 35%
      S5 — largest variance across 6 binary attributes (unbalanced profile)
    """
    sids, theta_df, resp_df, mastery_bin_df = _mask_sids()

    # Compute per-student stats
    item_cols = [c for c in resp_df.columns if c != 'student_id']
    records = []
    for sid in sids:
        trow = theta_df[theta_df['student_id'] == sid].iloc[0]
        theta_mean = trow[['theta1', 'theta2', 'theta3']].mean()

        rrow = resp_df[resp_df['student_id'] == sid].iloc[0]
        acc = rrow[item_cols].mean()

        mrow = mastery_bin_df[mastery_bin_df['student_id'] == sid].iloc[0]
        attr_var = mrow[ATTR_NAMES].var()

        records.append((sid, theta_mean, acc, attr_var))

    # Sort by ability
    by_ability = sorted(records, key=lambda x: x[1])

    selected: list[tuple[str, str]] = []

    # S1: highest theta_mean & accuracy > 75%
    for sid, th, acc, _ in reversed(by_ability):
        if acc > 0.75:
            selected.append((sid, f"优秀生: θ均值={th:.2f}, 正确率={acc:.1%}"))
            break
    else:
        sid, th, acc, _ = by_ability[-1]
        selected.append((sid, f"优秀生(近似): θ均值={th:.2f}, 正确率={acc:.1%}"))

    # S2: theta_mean in [0, 0.5], accuracy 55%-65%
    candidates = [x for x in by_ability if 0 <= x[1] <= 0.5 and 0.55 <= x[2] <= 0.65]
    if candidates:
        sid, th, acc, _ = candidates[len(candidates) // 2]
    else:
        sid, th, acc, _ = by_ability[len(by_ability) * 3 // 10]
    selected.append((sid, f"中等偏上: θ均值={th:.2f}, 正确率={acc:.1%}"))

    # S3: theta_mean in [-0.5, 0], accuracy 40%-55%
    candidates = [x for x in by_ability if -0.5 <= x[1] <= 0 and 0.40 <= x[2] <= 0.55]
    if candidates:
        sid, th, acc, _ = candidates[len(candidates) // 2]
    else:
        sid, th, acc, _ = by_ability[len(by_ability) * 6 // 10]
    selected.append((sid, f"中等偏下: θ均值={th:.2f}, 正确率={acc:.1%}"))

    # S4: lowest theta_mean & accuracy < 35%
    for sid, th, acc, _ in by_ability:
        if acc < 0.35:
            selected.append((sid, f"后进生: θ均值={th:.2f}, 正确率={acc:.1%}"))
            break
    else:
        sid, th, acc, _ = by_ability[0]
        selected.append((sid, f"后进生(近似): θ均值={th:.2f}, 正确率={acc:.1%}"))

    # S5: largest attribute variance (偏科生)
    by_var = sorted(records, key=lambda x: -x[3])
    used_ids = {s[0] for s in selected}
    for sid, th, acc, var in by_var:
        if sid not in used_ids:
            selected.append((sid, f"偏科生: 属性方差={var:.3f}, 正确率={acc:.1%}"))
            break

    return selected


# ──────────────────────────────────────────────
# 学生数据收集
# ──────────────────────────────────────────────

def _mastery_status(prob: float) -> str:
    return "已掌握" if prob >= 0.5 else "未掌握"


def _truncate_stem(stem: str, max_len: int = 60) -> str:
    return stem if len(stem) <= max_len else stem[:max_len] + "..."


def _pick_representative_items(
    sid: str, resp_df: pd.DataFrame, mastery_prob_df: pd.DataFrame,
    q_matrix: np.ndarray, items: dict, n_correct: int = 2, n_wrong: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Select representative correct & wrong items for a student.

    Correct items: student answered correctly AND item tests the student's
    strongest mastered attributes.
    Wrong items: student answered incorrectly AND item tests the student's
    weakest attributes.
    """
    item_cols = [c for c in resp_df.columns if c != 'student_id']
    item_ids = item_cols  # already match items_110.jsonl ids

    rrow = resp_df[resp_df['student_id'] == sid].iloc[0]
    prows = mastery_prob_df[mastery_prob_df['student_id'] == sid].iloc[0]
    mastery_probs = np.array([prows[a] for a in ATTR_NAMES])

    def _score(q_vec: np.ndarray, probs: np.ndarray) -> float:
        tested = q_vec.astype(bool)
        if tested.sum() == 0:
            return 0.5
        return float(probs[tested].mean())

    scored_correct = []
    scored_wrong = []
    for idx, iid in enumerate(item_ids):
        correct = int(rrow[iid])
        q_vec = q_matrix[idx]  # (6,)
        if iid not in items:
            continue
        stem = _truncate_stem(items[iid].get('stem', ''))
        score = _score(q_vec, mastery_probs)

        entry = {
            'id': iid,
            'stem': stem,
            'correct': correct,
            'knowledge_tag': items[iid].get('knowledge_tag', ''),
            'explanation': items[iid].get('explanation', '')[:80] + '...',
            'score': score,
        }
        if correct == 1:
            scored_correct.append(entry)
        else:
            scored_wrong.append(entry)

    # Sort: correct items by score descending (most representative of strengths)
    scored_correct.sort(key=lambda x: -x['score'])
    # Wrong items by score ascending (most representative of weaknesses)
    scored_wrong.sort(key=lambda x: x['score'])

    return scored_correct[:n_correct], scored_wrong[:n_wrong]


def collect_student_data(sid: str) -> dict:
    """收集该生的所有诊断所需数据."""
    theta_df = _load_csv(_THETA_PATH)
    resp_df = _load_csv(_RESPONSES_PATH)
    mastery_prob_df = _load_csv(_MASTERY_PROB_PATH)
    mastery_bin_df = _load_csv(_MASTERY_BIN_PATH)
    items = _load_items()
    q_matrix = _load_q_matrix()
    llm_proc = _load_llm_processes()

    # Basic info
    trow = theta_df[theta_df['student_id'] == sid].iloc[0]
    theta1, theta2, theta3 = trow['theta1'], trow['theta2'], trow['theta3']
    theta_mean = (theta1 + theta2 + theta3) / 3

    # Accuracy
    item_cols = [c for c in resp_df.columns if c != 'student_id']
    rrow = resp_df[resp_df['student_id'] == sid].iloc[0]
    accuracy = float(rrow[item_cols].mean())

    # Mastery
    mrow = mastery_prob_df[mastery_prob_df['student_id'] == sid]
    mastery_probs = [float(mrow[a].iloc[0]) for a in ATTR_NAMES]

    # Representative items
    correct_items, wrong_items = _pick_representative_items(
        sid, resp_df, mastery_prob_df, q_matrix, items,
    )

    # LLM processes
    student_process = llm_proc.get(sid, [])
    wrong_ids = {w['id'] for w in wrong_items}
    llm_fragments = [
        step for step in student_process
        if step.get('exercise_id') in wrong_ids
    ]

    return {
        'student_id': sid,
        'theta1': float(theta1),
        'theta2': float(theta2),
        'theta3': float(theta3),
        'theta_mean': float(theta_mean),
        'accuracy': accuracy,
        'mastery_probs': mastery_probs,
        'correct_items': correct_items,
        'wrong_items': wrong_items,
        'llm_fragments': llm_fragments,
    }


# ──────────────────────────────────────────────
# Prompt 构造
# ──────────────────────────────────────────────

def build_prompt(data: dict) -> str:
    """Construct the full diagnosis report Prompt."""
    sid = data['student_id']

    # Basic profile
    profile = (
        f"【学生基本画像】\n\n"
        f"学生编号: {sid}\n\n"
        f"三维认知能力: "
        f"θ₁(记忆+理解)={data['theta1']:.2f}, "
        f"θ₂(应用+分析)={data['theta2']:.2f}, "
        f"θ₃(评价+创造)={data['theta3']:.2f}\n\n"
        f"整体正确率: {data['accuracy']:.1%}\n\n"
    )

    # Attribute diagnosis
    attr_lines = ["【布鲁姆认知属性诊断结果】\n\n",
                  "属性\t掌握概率\t掌握状态\n"]
    for label, prob in zip(ATTR_LABELS, data['mastery_probs']):
        status = _mastery_status(prob)
        attr_lines.append(f"{label}\t{prob:.2f}\t{status}\n")
    attr_lines.append("\n")
    attr_section = ''.join(attr_lines)

    # Typical performance
    perf_lines = ["【典型作答表现】\n\n"]
    perf_lines.append("答对题目（代表性）:\n")
    for item in data['correct_items']:
        perf_lines.append(
            f"- {item['id']}: {item['stem']} "
            f"[知识点: {item['knowledge_tag']}] "
            f"(正确: ✓)\n"
        )
    perf_lines.append("\n答错题目（代表性）:\n")
    for item in data['wrong_items']:
        perf_lines.append(
            f"- {item['id']}: {item['stem']} "
            f"[知识点: {item['knowledge_tag']}] "
            f"(正确: ✗)\n"
        )
    perf_lines.append("\n")
    perf_section = ''.join(perf_lines)

    # LLM process fragments
    llm_section = "【LLM解题过程片段】\n\n"
    if data['llm_fragments']:
        for step in data['llm_fragments']:
            content = step.get('reasoning', step.get('content', ''))
            eid = step.get('exercise_id', step.get('id', 'unknown'))
            if content:
                llm_section += f"题目 {eid}:\n{content}\n\n"
    else:
        llm_section += "（该生暂无 LLM 解题过程记录）\n\n"

    # Full prompt
    prompt = (
        "你是一位经验丰富的教育诊断专家。请根据以下信息，为一名高中生物理学习"
        "撰写一份个性化的认知诊断报告。\n\n"
        f"{profile}"
        f"{attr_section}"
        f"{perf_section}"
        f"{llm_section}"
        "请按以下结构输出诊断报告：\n\n"
        f"学生{sid}认知诊断报告\n\n"
        "一、总体评价\n"
        "（2-3句话，概括该生的整体学习水平和认知特点）\n\n"
        "二、优势属性\n"
        "（列出掌握概率最高的2-3个属性，结合具体题目的作答表现说明理由）\n\n"
        "三、薄弱属性\n"
        "（列出掌握概率最低的2-3个属性，结合错题和解题过程片段说明具体存在的问题）\n\n"
        "四、典型错误分析\n"
        "（从错题中提炼出该生反复出现的错误模式，如公式混用、概念理解偏差、"
        "分析路径错误等，引用LLM解题过程的原文作为证据）\n\n"
        "五、改进建议\n"
        "（针对薄弱属性提出具体、可操作的学习建议，如「加强匀变速运动公式的推导练习」、"
        "「通过v-t图像辅助理解追及问题的物理过程」等）\n\n"
        "六、不确定性说明\n"
        "（指出本诊断报告基于模型估计，存在一定不确定性。"
        "如某属性概率接近0.5，说明模型对该属性的诊断可信度较低，"
        "建议教师结合课堂表现综合判断。）\n"
    )
    return prompt


# ──────────────────────────────────────────────
# 报告生成与保存
# ──────────────────────────────────────────────

async def generate_report(sid: str, client: LLMClient) -> Path:
    """单名学生: 收集数据 → 构造 Prompt → 调用 LLM → 保存 Markdown."""
    print(f"\n{'=' * 60}")
    print(f"  生成报告: {sid}")
    print(f"{'=' * 60}")

    data = collect_student_data(sid)

    prompt = build_prompt(data)

    print(f"  调用 DeepSeek ...")
    report_text = await client.generate(prompt)

    # Save report
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = _OUTPUT_DIR / f"diagnosis_report_{sid}.md"
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"  已保存 → {out_path}")
    return out_path


async def run_all():
    """主流程: 选择 5 名学生 → 生成报告 → 输出汇总表."""
    print("=" * 60)
    print("  认知诊断报告生成器")
    print("=" * 60)

    # 1. 选择学生
    print("\n[1/3] 选取代表性学生 ...")
    selected = select_representative_students()
    print(f"  选取 {len(selected)} 名学生:")
    for sid, reason in selected:
        print(f"    {sid}: {reason}")

    # 2. 逐份生成报告
    print("\n[2/3] 生成诊断报告 ...")
    client = LLMClient()
    summary_rows = []
    try:
        for sid, reason in selected:
            data = collect_student_data(sid)
            report_path = await generate_report(sid, client)

            # Determine superior and weak attributes
            probs = data['mastery_probs']
            sorted_idx = np.argsort(probs)[::-1]
            superior = [ATTR_LABELS[i] for i in sorted_idx[:3]]
            weak = [ATTR_LABELS[i] for i in sorted_idx[-3:]]

            summary_rows.append({
                'student_id': sid,
                'theta_mean': round(data['theta_mean'], 4),
                '正确率': round(data['accuracy'], 4),
                '优势属性': '、'.join(superior),
                '薄弱属性': '、'.join(weak),
                '报告路径': str(report_path),
            })
    finally:
        await client.close()

    # 3. 汇总表
    print("\n[3/3] 保存汇总表 ...")
    summary_df = pd.DataFrame(summary_rows)
    summary_path = _OUTPUT_DIR / 'diagnosis_summary.csv'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    print(f"  已保存 → {summary_path}")

    print(f"\n{'=' * 60}")
    print(f"  全部完成! 共生成 {len(summary_rows)} 份诊断报告")
    print(f"  报告目录: {_OUTPUT_DIR}")
    print(f"{'=' * 60}")


if __name__ == '__main__':
    asyncio.run(run_all())
