from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging
from openai import OpenAI

OP_NAME = "get_prompt_by_row_new_mapper"


@OPERATORS.register_module(OP_NAME)
class GetPromptByRowNewMapper(Mapper):
    """根据股票代码和行情数据，调用 Gitee AI (Qwen2) 生成深度金融分析提示。"""

    def __init__(
        self,
        symbol_key: str = "symbol",
        row_text_key: str = "text",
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
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

        # 懒加载初始化，防止多进程 fork 时的连接池异常
        self.client = None
        logging.info(
            f"算子 {OP_NAME} 初始化完成。映射字段: {symbol_key} & {row_text_key} -> {output_key}"
        )

    def _get_client(self):
        """按需在进程内创建客户端实例"""
        if self.client is None:
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def get_prompt_by_row_new(self, symbol: str, text: str) -> str:
        """核心业务逻辑：构造 Prompt 并请求 LLM"""
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位专业的金融分析师。请基于提供的股票代码和详细财务/行情数据，生成一份结构化的中文分析提示。分析应包含基本面解读、价格预期、风险点提示，字数控制在 150-300 字。",
                    },
                    {
                        "role": "user",
                        "content": f"股票代码：{symbol}\n行情数据：{text}\n\n请针对以上信息生成专业的分析提示文本。",
                    },
                ],
                temperature=0.7,
                max_tokens=600,
                timeout=60,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"{OP_NAME} 生成失败 (Symbol: {symbol}): {str(e)}")
            return f"API 请求异常：{str(e)}"

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Data-Juicer 处理主入口"""
        symbol = sample.get(self.symbol_key, "")
        text = sample.get(self.row_text_key, "")

        if not symbol or not text:
            logging.debug(f"{OP_NAME} 字段缺失，跳过处理")
            sample[self.output_key] = "数据缺失"
            return sample

        # 执行 API 调用
        sample[self.output_key] = self.get_prompt_by_row_new(symbol, text)
        return sample
