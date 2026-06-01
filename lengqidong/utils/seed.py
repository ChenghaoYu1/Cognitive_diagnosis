"""
工具模块
"""
from .seed import set_global_seed, get_rng, SeedContext

__all__ = ['set_global_seed', 'get_rng', 'SeedContext']