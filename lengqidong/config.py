"""
系统配置模块
"""
import os
from datetime import datetime
from typing import Optional


class Settings:
    # 服务器配置
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = True
    
    # Silicon Flow API配置
    SILICON_FLOW_API_KEY: str = "sk-umesnjymhpzmngnccbltqjllsnxvpkgsgaehkvdqmeywdhhq"
    SILICON_FLOW_BASE_URL: str = "https://api.siliconflow.cn/v1"
    
    # 模型配置
    REASONING_MODEL: str = "deepseek-ai/DeepSeek-V4-Flash"
    DIALOGUE_MODEL: str = "deepseek-ai/DeepSeek-V4-Flash"
    EMBEDDING_MODEL: str = "Qwen/Qwen3-Embedding-8B"
    RERANKER_MODEL: str = "Qwen/Qwen3-Reranker-8B"
    
    # 数据库配置
    DATABASE_URL: str = "sqlite+aiosqlite:///./learning_system.db"
    
    # Neo4j配置
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_URL: str = "bolt://localhost:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = "knowledge123"
    
    # Weaviate配置
    WEAVIATE_HOST: str = "localhost"
    WEAVIATE_PORT: int = 8080
    WEAVIATE_SCHEME: str = "http"
    
    # Redis配置
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_DB: int = 0
    
    # 智能体配置
    MAX_RETRY_ATTEMPTS: int = 3
    TIMEOUT_SECONDS: int = 30
    CONTEXT_WINDOW: int = 32000
    
    # 认知诊断配置
    MASTERY_THRESHOLD: float = 0.7
    CONFIDENCE_THRESHOLD: float = 0.8
    MIN_ASSESSMENT_COUNT: int = 3
    
    # 学习路径配置
    MAX_PATH_LENGTH: int = 10
    DIFFICULTY_LEVELS: list = ["初级", "中级", "高级"]
    LEARNING_STYLES: list = ["分析型", "实验型", "系统型", "视觉型"]
    
    # 日志配置
    LOG_LEVEL: str = "INFO"
    LOG_FILE: str = "logs/system.log"
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"  # 忽略额外的环境变量
    
    @staticmethod
    def get_timestamp() -> str:
        """获取当前时间戳"""
        return datetime.now().isoformat()
    
    def get_model_config(self, model_type: str) -> dict:
        """获取模型配置"""
        config = {
            "api_key": self.SILICON_FLOW_API_KEY,
            "base_url": self.SILICON_FLOW_BASE_URL,
            "timeout": self.TIMEOUT_SECONDS,
            "max_retries": self.MAX_RETRY_ATTEMPTS,
        }
        
        if model_type == "reasoning":
            config["model"] = self.REASONING_MODEL
        elif model_type == "dialogue":
            config["model"] = self.DIALOGUE_MODEL
        elif model_type == "embedding":
            config["model"] = self.EMBEDDING_MODEL
        elif model_type == "reranker":
            config["model"] = self.RERANKER_MODEL
        
        return config


# 创建全局设置实例
settings = Settings()