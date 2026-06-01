# lengqidong — LLM 增强的认知诊断评估系统

利用大语言模型的链式推理能力构建 Q 矩阵，结合多种认知诊断模型（CDM）对学生布鲁姆认知维度掌握状态进行精准诊断。

## 项目概述

本系统模拟 100 名学生作答 110 道物理试题，通过 LLM 三轮链式推理（试题设计专家 → 一线物理教师 → 仲裁专家）构建 Q 矩阵及软权重，驱动五种认知诊断模型进行对比评估：

| 模型 | 说明 |
|------|------|
| **DINA** | 确定性输入噪声"与"门模型（EM 算法） |
| **G-DINA** | 广义 DINA，允许属性间补偿效应 |
| **NeuralCDM** | 基于神经网络的认知诊断模型 |
| **wDINA** | 加权 DINA，融入 LLM 软权重 |
| **Conf-NeuralCDM** | 含可学习软权重变换的 NeuralCDM |

项目包含完整管线：数据仿真 → 模型训练 → 实验评估 → 报告生成。

## 目录结构

```
lengqidong/
├── cdm/                  # 认知诊断模型实现
│   ├── dina.py           # DINA 模型
│   ├── gdina.py          # G-DINA 模型
│   ├── neural_cdm.py     # NeuralCDM v2
│   ├── wdina.py          # 加权 DINA（LLM 软权重）
│   ├── conf_neural_cdm.py# Conf-NeuralCDM
│   ├── bloom_relation_inference.py  # 布鲁姆维度关系贝叶斯推断
│   ├── personal_q_matrix.py         # 个性化 Q 矩阵推断
│   └── adaptive_bloom_assessment.py # 自适应评估
├── simulation/           # 仿真数据生成
│   ├── item_preprocessor.py       # 题目预处理
│   ├── student_generator.py       # 学生能力生成
│   ├── mirt_params.py             # 多维 IRT 参数映射
│   ├── response_generator.py      # 作答矩阵生成
│   ├── calibrate_irt_params.py    # IRT 参数校准
│   └── q_matrix/                  # Q 矩阵构建
│       └── builder.py             # LLM 链式推理 Q 矩阵构建
├── experiments/          # 实验与消融研究
│   ├── benchmark.py           # 五模型对比基准
│   ├── ablation.py            # 消融实验
│   ├── noise.py               # 噪声鲁棒性
│   ├── cold_start.py          # 冷启动实验
│   ├── theta_recovery.py      # 能力参数恢复
│   ├── mastery_recovery.py    # 掌握状态恢复
│   ├── interpretability_eval.py # 可解释性评估
│   ├── alignment_check.py     # LLM 权重与数据对齐检查
│   └── fix_soft_weights.py    # 基于效果量的权重修正
├── report/               # 报告与可视化
│   ├── generator.py      # LLM 诊断报告生成
│   └── visualizer.py     # 论文图表生成
├── utils/                # 工具模块
│   ├── data_loader.py    # 数据加载封装
│   └── seed.py           # 随机种子管理
├── src/llm/
│   └── llm_client.py     # LLM API 客户端
├── docs/
│   └── prompts.md        # Prompt 设计文档
├── data/                 # 数据文件
│   ├── raw/              # 原始题目数据
│   └── processed/        # 处理后数据
├── configs/
│   └── default.yaml      # 模型与生成配置
├── config.py             # 系统配置
├── run_all.py            # 一键复现脚本
└── tests/                # 单元测试
```

## 快速开始

### 环境要求

- Python 3.8+
- PyTorch、NumPy、Pandas、SciPy、Matplotlib、scikit-learn、httpx

### 安装

```bash
pip install numpy pandas torch scipy matplotlib scikit-learn httpx pyyaml
```

### 配置 API Key

编辑 `configs/default.yaml`：

```yaml
model:
  api_key: "your-siliconflow-api-key"
```

或在环境变量中设置 `SILICON_FLOW_API_KEY`。

### 运行

一键执行全部管线（4 阶段 22 步）：

```bash
python run_all.py
```

常用选项：

| 选项 | 说明 |
|------|------|
| `--force` | 强制重新运行所有步骤 |
| `--skip-llm` | 跳过 LLM 调用（改用规则标注） |
| `--no-stop` | 单步出错后继续执行后续步骤 |

### 管线阶段

| 阶段 | 内容 |
|------|------|
| 0: 环境检查 | 检测 Python 版本及依赖库 |
| 1: 数据准备 | 题目预处理 → 学生生成 → Q 矩阵构建（LLM）→ IRT 参数 → 作答生成 → 质量校验 |
| 2: 模型训练 | DINA → G-DINA → NeuralCDM → wDINA → Conf-NeuralCDM → 个人 Q 矩阵融合 |
| 3: 实验评估 | 模型对比 → θ 恢复 → 消融 → 噪声 → 冷启动 → 掌握恢复 → 可解释性 |
| 4: 报告与可视化 | 诊断报告 → 图表生成 |

### 运行特定模块

```bash
# 单模型训练
python cdm/dina.py

# 演示：对比三名学生的诊断结果
python demo_diagnose_three_students.py

# 使用融合 Q 矩阵重跑模型
python run_with_fused_q.py
```

## 方法

### LLM 链式推理 Q 矩阵

采用三轮链式推理构建 Q 矩阵（布鲁姆六大维度：记忆、理解、应用、分析、评价、创造）：

1. **Round A — 试题设计专家**：从命题意图分析认知维度
2. **Round B — 一线物理教师**：从学生实际解题过程验证/修正
3. **Round C — 仲裁专家**：综合前两轮做出最终裁决

输出包含：
- **硬标签**：Round C 的二值判断
- **软权重**：三轮一致率（0, 1/3, 2/3, 1）
- **置信度**：各轮估计的置信水平
- **证据链**：每轮判断的文本依据

详见 `docs/prompts.md`。

### 认知诊断模型

- **DINA**: 含 slip/guess 参数的 EM 算法，log-space 计算避免下溢
- **G-DINA**: 允许属性间交互效应
- **NeuralCDM**: 嵌入层 + 自定义损失（含先验正则 + 一致性约束），CosineAnnealingLR 调度
- **wDINA**: 将 LLM 软权重作为先验注入 DINA
- **Conf-NeuralCDM**: 可学习的软权重变换层

### 自适应评估

`adaptive_bloom_assessment.py` 实现贝叶斯自适应评估：
- Beta-Bernoulli 建模逐题更新掌握后验
- 基于信息增益的自适应选题策略
- 利用布鲁姆维度层级关系进行传播推理
- 收敛检测（KL 散度监控）

## 实验

| 实验 | 说明 |
|------|------|
| 模型对比 | 五模型在 ACC/AUC/RMSE 上的对比 |
| 消融实验 | 逐一移除各组件的贡献分析 |
| 噪声鲁棒性 | 不同噪声水平下的性能衰减 |
| 冷启动 | 新题无数据时的诊断能力 |
| θ 恢复 | 能力参数的重建精度 |
| 掌握恢复 | 掌握向量的恢复率 |
| 可解释性 | 模型输出与认知理论的一致性 |

## License

MIT
