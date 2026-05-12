from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging
from openai import OpenAI

OP_NAME = "get_current_basics_mapper"


@OPERATORS.register_module(OP_NAME)
class GetCurrentBasicsMapper(Mapper):
    """根据股票代码和日期，调用 Gitee AI 生成深度基本面分析数据描述。"""

    def __init__(
        self,
        symbol_key: str = "symbol",
        curday_key: str = "curday",
        output_key: str = "current_basics",
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.symbol_key = symbol_key
        self.curday_key = curday_key
        self.output_key = output_key
        self.api_key = api_key
        self.base_url = base_url
        self.model = model

        # 懒加载初始化，确保多进程安全
        self.client = None
        logging.info(f"[{OP_NAME}] 算子初始化完成。")

    def _get_client(self):
        if self.client is None:
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def generate_current_basics(self, symbol: str, curday: str) -> str:
        """核心业务逻辑：调用 LLM 模拟财务报表和关键指标描述"""
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "你是一位专业的金融分析师。请根据股票代码和指定日期，生成一份详细的当前基本面描述文本。用中文撰写，控制在 300-500 字，包括：市值、市盈率、市净率、ROE、营收增长、净利润增长、资产负债率、自由现金流、股息率、最新财务表现和关键指标。",
                    },
                    {
                        "role": "user",
                        "content": f"股票代码：{symbol}\n指定日期：{curday or '最新日期'}\n\n请生成该股票在该日期的基本面描述。",
                    },
                ],
                temperature=0.7,
                max_tokens=800,
                timeout=60,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"{OP_NAME} 异常 (Symbol: {symbol}): {e}")
            return f"基本面数据生成失败：{str(e)}"

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """Data-Juicer 处理主入口"""
        symbol = sample.get(self.symbol_key, "")
        curday = sample.get(self.curday_key, "")

        if not symbol:
            sample[self.output_key] = "缺少股票代码，无法获取基本面"
            return sample

        # 调用生成函数并存储结果
        sample[self.output_key] = self.generate_current_basics(symbol, curday)
        return sample
