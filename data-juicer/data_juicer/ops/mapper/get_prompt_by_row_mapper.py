# data_juicer/ops/mapper/get_prompt_by_row.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging
from openai import OpenAI

OP_NAME = "get_prompt_by_row_mapper"


@OPERATORS.register_module(OP_NAME)
class GetPromptByRowMapper(Mapper):
    """根据股票代码和数据行内容，调用大模型生成专业的金融分析提示。"""

    def __init__(
        self,
        symbol_key: str = "symbol",
        row_text_key: str = "row_text",
        output_key: str = "prompt",
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.symbol_key = symbol_key
        self.row_text_key = row_text_key
        self.output_key = output_key
        self.model = model
        self.base_url = base_url
        self.api_key = api_key

        # 初始设为 None，避免多进程分发时的 SSLContext 序列化错误
        self.client = None
        logging.info(f"算子 {OP_NAME} 初始化完成。")

    def _get_client(self):
        """私有方法：在各子进程内部按需创建 OpenAI 客户端"""
        if self.client is None:
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def get_prompt_by_row(self, symbol: str, row_text: str) -> str:
        """核心业务逻辑：调用大模型生成分析文本"""
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位专业的金融分析师，请根据提供的股票代码和数据行内容，生成一份专业的分析提示文本。用中文撰写，控制在 150-300 字。",
                    },
                    {
                        "role": "user",
                        "content": f"股票代码：{symbol}\n数据行内容：{row_text}\n\n请生成分析提示，包括对公司基本面的影响、价格预期、风险机会点和投资建议。",
                    },
                ],
                temperature=0.7,
                max_tokens=600,
                timeout=60,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"{OP_NAME} 生成失败 (Symbol: {symbol}): {str(e)}")
            return f"API 生成失败：{str(e)}"

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Data-Juicer 算子主入口"""
        symbol = sample.get(self.symbol_key, "")
        row_text = sample.get(self.row_text_key, "")

        if not symbol or not row_text:
            sample[self.output_key] = "缺少股票代码或数据行内容"
            return sample

        # 调用核心函数并存储结果
        sample[self.output_key] = self.get_prompt_by_row(symbol, row_text)
        return sample
