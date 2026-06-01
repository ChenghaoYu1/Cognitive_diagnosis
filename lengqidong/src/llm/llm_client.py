"""
异步 LLM 客户端模块
==================
支持 OpenAI-compatible API（如 DeepSeek、OpenAI 等）
"""

import asyncio
import json
import os
from typing import Optional, Dict, Any, List
from pathlib import Path
import yaml
import httpx


class LLMClient:
    """异步 LLM 客户端"""

    def __init__(self, config_path: Optional[Path] = None):
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent.parent / 'configs' / 'default.yaml'

        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

        model_cfg = self.config['model']
        self.model_name = model_cfg['name']
        self.api_base = model_cfg['api_base']
        self.api_key = model_cfg.get('api_key', '') or os.environ.get(model_cfg.get('api_key_env', 'DEEPSEEK_API_KEY'), '')
        self.temperature = model_cfg.get('temperature', 0.5)
        self.max_tokens = model_cfg.get('max_tokens', 2000)

    async def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """异步生成文本

        参数:
            prompt       — 输入提示词
            temperature  — 温度参数（可选，默认使用配置）
            max_tokens   — 最大输出长度（可选，默认使用配置）

        返回:
            response — LLM 返回的文本
        """
        temp = temperature if temperature is not None else self.temperature
        tokens = max_tokens if max_tokens is not None else self.max_tokens

        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {self.api_key}',
        }

        payload = {
            'model': self.model_name,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': temp,
            'max_tokens': tokens,
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f'{self.api_base}/chat/completions',
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            data = response.json()
            return data['choices'][0]['message']['content']

    async def generate_json(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """异步生成并解析 JSON

        返回:
            dict — 解析后的 JSON 对象
        """
        text = await self.generate(prompt, temperature, max_tokens)
        text = text.strip()
        if text.startswith('```json'):
            text = text[7:]
        if text.startswith('```'):
            text = text[3:]
        if text.endswith('```'):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f'JSON 解析失败: {e}\n原始文本: {text[:500]}')


class AsyncLLMBatchGenerator:
    """异步批量生成器（带信号量控制并发）"""

    def __init__(
        self,
        client: LLMClient,
        max_concurrency: int = 5,
        max_retries: int = 2,
    ):
        self.client = client
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.semaphore = asyncio.Semaphore(max_concurrency)

    async def generate_one(
        self,
        prompt: str,
        idx: int,
        temperature: float = 0.5,
        max_tokens: int = 2000,
    ) -> tuple[int, Optional[Dict[str, Any]], Optional[str]]:
        """生成单个题目（带重试）

        返回:
            (idx, result, error_msg)
        """
        async with self.semaphore:
            for attempt in range(self.max_retries + 1):
                try:
                    result = await self.client.generate_json(
                        prompt, temperature, max_tokens
                    )
                    return idx, result, None
                except Exception as e:
                    if attempt == self.max_retries:
                        return idx, None, str(e)
                    await asyncio.sleep(1.0)
            return idx, None, 'Max retries exceeded'

    async def generate_batch(
        self,
        prompts: List[str],
        temperature: float = 0.5,
        max_tokens: int = 2000,
    ) -> List[tuple[int, Optional[Dict[str, Any]], Optional[str]]]:
        """批量生成

        返回:
            list of (idx, result, error_msg)
        """
        tasks = [
            self.generate_one(prompt, idx, temperature, max_tokens)
            for idx, prompt in enumerate(prompts)
        ]
        return await asyncio.gather(*tasks)