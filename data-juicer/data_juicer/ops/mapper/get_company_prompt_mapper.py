# data_juicer/ops/mapper/get_company_prompt.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging
import os
from openai import OpenAI

OP_NAME = "get_company_prompt_mapper"


@OPERATORS.register_module(OP_NAME)
class GetCompanyPromptMapper(Mapper):
    def __init__(
        self,
        symbol_key: str = "symbol",
        output_key: str = "company_prompt",
        api_key: str = None,
        base_url: str = "",
        model: str = "",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.symbol_key = symbol_key
        self.output_key = output_key
        self.model = model
        self.base_url = base_url
        self.api_key = (
            api_key or os.getenv("OPENAI_API_KEY") or os.getenv("GROK_API_KEY")
        )

        # 关键修改：初始化时不创建 client
        self.client = None
        logging.info(f"{OP_NAME} 初始化完成。")

    def _get_client(self):
        """延迟加载：确保在每个子进程内独立创建 client"""
        if self.client is None:
            if not self.api_key:
                raise ValueError(f"{OP_NAME}: 缺少 API KEY")
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def get_company_prompt(self, symbol: str) -> str:
        # 使用私有方法获取 client
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "你是一位专业的金融分析师..."},
                    {
                        "role": "user",
                        "content": f"请生成股票 {symbol} 的详细公司介绍。",
                    },
                ],
                temperature=0.7,
                max_tokens=800,
                timeout=60,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"LLM 生成失败 ({symbol}): {str(e)}")
            return f"API 生成失败：{str(e)}"

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        symbol = sample.get(self.symbol_key, "")
        if not symbol:
            sample[self.output_key] = "无股票代码"
            return sample

        generated_prompt = self.get_company_prompt(symbol)
        sample[self.output_key] = generated_prompt
        return sample
