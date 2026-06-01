"""
数据加载工具模块
================
统一管理所有数据文件的加载，包含异常处理和路径验证。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List, Optional


def get_project_root() -> Path:
    """获取项目根目录"""
    return Path(__file__).resolve().parent.parent


def safe_load_csv(path: Path, description: str = "数据文件") -> pd.DataFrame:
    """安全加载CSV文件

    参数:
        path        — 文件路径
        description — 文件描述（用于错误信息）

    返回:
        DataFrame

    异常:
        FileNotFoundError — 文件不存在
        ValueError        — 文件格式错误
    """
    if not path.exists():
        raise FileNotFoundError(f"{description}不存在: {path}")
    try:
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"{description}为空: {path}")
        return df
    except pd.errors.EmptyDataError:
        raise ValueError(f"{description}无有效数据: {path}")
    except Exception as e:
        raise ValueError(f"加载{description}失败: {path}, 错误: {e}")


def safe_load_npy(path: Path, description: str = "数据文件") -> np.ndarray:
    """安全加载NPY文件

    参数:
        path        — 文件路径
        description — 文件描述

    返回:
        numpy数组
    """
    if not path.exists():
        raise FileNotFoundError(f"{description}不存在: {path}")
    try:
        return np.load(path)
    except Exception as e:
        raise ValueError(f"加载{description}失败: {path}, 错误: {e}")


def safe_load_npy_pickle(path: Path, description: str = "数据文件") -> np.ndarray:
    """安全加载NPY文件（允许pickle）"""
    if not path.exists():
        raise FileNotFoundError(f"{description}不存在: {path}")
    try:
        return np.load(path, allow_pickle=True)
    except Exception as e:
        raise ValueError(f"加载{description}失败: {path}, 错误: {e}")


class DataLoader:
    """数据加载器

    统一管理所有数据文件的加载路径和异常处理。

    用法:
        loader = DataLoader()
        R, item_ids = loader.load_responses()
        Q = loader.load_q_matrix()
    """

    def __init__(self, project_root: Path = None):
        self.root = project_root or get_project_root()
        self.data_dir = self.root / 'data' / 'processed'
        self.output_dir = self.root / 'outputs'

    def load_responses(self) -> Tuple[np.ndarray, List[str]]:
        """加载作答矩阵

        返回:
            R        — (N, J) 作答矩阵
            item_ids — 题目ID列表
        """
        path = self.data_dir / 'irt_responses_110.csv'
        df = safe_load_csv(path, "作答矩阵")
        item_ids = [c for c in df.columns if c != 'student_id']
        R = df[item_ids].values
        return R, item_ids, df['student_id'].tolist()

    def load_true_mastery(self) -> Tuple[np.ndarray, List[str]]:
        """加载真实掌握向量

        返回:
            mastery   — (N, K) 掌握矩阵
            attr_names — 属性名称列表
        """
        path = self.data_dir / 'student_mastery_true.csv'
        df = safe_load_csv(path, "真实掌握向量")
        attr_names = ['memory', 'comprehension', 'application',
                      'analysis', 'evaluation', 'creation']
        return df[attr_names].values, attr_names

    def load_q_matrix(self, use_fused: bool = True) -> np.ndarray:
        """加载二值Q矩阵
        
        参数:
            use_fused — 是否使用融合后的Q矩阵（默认True）
                       如果融合矩阵存在，优先使用融合结果
                       否则回退到LLM标定的原始矩阵
        """
        fused_path = self.output_dir / 'fused_q_matrix_binary.npy'
        original_path = self.output_dir / 'q_matrix_110.npy'
        
        if use_fused and fused_path.exists():
            return safe_load_npy(fused_path, "融合Q矩阵")
        else:
            return safe_load_npy(original_path, "Q矩阵")

    def load_q_soft(self) -> np.ndarray:
        """加载软权重矩阵"""
        path = self.output_dir / 'q_soft_weights_110.npy'
        return safe_load_npy(path, "软权重矩阵")

    def load_student_theta(self) -> Tuple[np.ndarray, List[str]]:
        """加载学生能力θ"""
        path = self.data_dir / 'student_theta.csv'
        df = safe_load_csv(path, "学生能力")
        theta_cols = ['theta1', 'theta2', 'theta3']
        return df[theta_cols].values, df['student_id'].tolist()

    def load_item_params(self) -> Tuple[np.ndarray, List[str]]:
        """加载IRT题目参数"""
        path = self.data_dir / 'item_params.csv'
        df = safe_load_csv(path, "题目参数")
        param_cols = ['a1', 'a2', 'a3', 'b', 'c']
        return df[param_cols].values, df['item_id'].tolist()

    def load_model_mastery(self, model_name: str) -> Optional[np.ndarray]:
        """加载模型输出的掌握概率

        参数:
            model_name — 模型名称（如 'dina', 'wdina'）

        返回:
            mastery_prob — (N, K) 掌握概率矩阵，文件不存在返回None
        """
        file_map = {
            'dina': 'dina_mastery_prob.csv',
            'gdina': 'gdina_mastery_prob.csv',
            'neuralcdm': 'neuralcdm_mastery_prob.csv',
            'wdina': 'wdina_mastery_prob.csv',
            'conf_neuralcdm': 'conf_neuralcdm_mastery_prob.csv',
        }
        if model_name.lower() not in file_map:
            return None

        path = self.output_dir / file_map[model_name.lower()]
        if not path.exists():
            return None

        df = pd.read_csv(path)
        attr_names = ['memory', 'comprehension', 'application',
                      'analysis', 'evaluation', 'creation']
        return df[attr_names].values

    def check_all_files(self) -> dict:
        """检查所有必需文件是否存在

        返回:
            {文件名: 是否存在}
        """
        files = {
            'responses': self.data_dir / 'irt_responses_110.csv',
            'true_mastery': self.data_dir / 'student_mastery_true.csv',
            'student_theta': self.data_dir / 'student_theta.csv',
            'item_params': self.data_dir / 'item_params.csv',
            'q_matrix': self.output_dir / 'q_matrix_110.npy',
            'q_soft': self.output_dir / 'q_soft_weights_110.npy',
        }
        return {name: path.exists() for name, path in files.items()}

    def print_status(self):
        """打印数据文件状态"""
        status = self.check_all_files()
        print("\n数据文件状态:")
        print("-" * 40)
        for name, exists in status.items():
            icon = "✓" if exists else "✗"
            print(f"  {icon} {name}")
        print("-" * 40)
        all_ok = all(status.values())
        print(f"  状态: {'完整' if all_ok else '缺失文件'}")
