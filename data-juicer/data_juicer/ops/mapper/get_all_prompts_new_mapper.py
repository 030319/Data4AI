from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
from openai import OpenAI

OP_NAME = "get_all_prompts_new_mapper"


@OPERATORS.register_module(OP_NAME)
class GetAllPromptsNewMapper(Mapper):
    """Text 模式算子：从 text 字段读取行情并生成训练提示词。"""

    def __init__(
        self,
        symbol_key: str = "symbol",
        row_text_key: str = "text",  # 默认改为 text 模式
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

        self.client = None

    def _get_client(self):
        if self.client is None:
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        # 从 sample 中提取 symbol 和 text (由 Data-Juicer 统一载入)
        symbol = sample.get(self.symbol_key, "")
        text = sample.get(self.row_text_key, "")

        if not symbol or not text:
            sample[self.output_key] = "数据缺失"
            return sample

        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位专业的A股金融分析师，负责生成深度训练提示词。",
                    },
                    {
                        "role": "user",
                        "content": f"股票：{symbol}\n行情：{text}\n\n请生成包含基本面、历史模拟及预测逻辑的 300 字训练提示。",
                    },
                ],
                temperature=0.7,
            )
            sample[self.output_key] = response.choices[0].message.content.strip()
        except Exception as e:
            sample[self.output_key] = f"Error: {str(e)}"

        return sample
