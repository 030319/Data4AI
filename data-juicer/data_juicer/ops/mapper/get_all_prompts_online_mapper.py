from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any, List
import logging
from openai import OpenAI

OP_NAME = "get_all_prompts_online_mapper"


@OPERATORS.register_module(OP_NAME)
class GetAllPromptsOnlineMapper(Mapper):
    """在线推理提示生成算子：结合股票代码、实时行情(text)和历史新闻生成预测 Prompt。"""

    def __init__(
        self,
        symbol_key: str = "symbol",
        row_text_key: str = "text",  # 对应 JSONL 中的行情文本
        news_key: str = "news",  # 对应 JSONL 中的历史新闻列表字段
        output_key: str = "online_prompt",
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        with_basics: bool = True,
        max_news_perweek: int = 3,
        weeks_before: int = 2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.symbol_key = symbol_key
        self.row_text_key = row_text_key
        self.news_key = news_key
        self.output_key = output_key
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.with_basics = with_basics
        self.max_news_perweek = max_news_perweek
        self.weeks_before = weeks_before

        self.client = None
        logging.info(f"[{OP_NAME}] 算子初始化完成。")

    def _get_client(self):
        if self.client is None:
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def get_all_prompts_online(self, symbol: str, text: str, news: List[str]) -> str:
        client = self._get_client()

        # 1. 格式化用户输入：组合代码、行情和新闻
        user_content = f"股票代码：{symbol}\n当前数据：{text}\n"
        if news and isinstance(news, list):
            # 限制新闻数量，模拟 weeks_before * max_news_perweek
            limit = self.weeks_before * self.max_news_perweek
            news_str = "\n".join([f"- {n}" for n in news[:limit]])
            user_content += f"近期历史新闻：\n{news_str}"

        # 2. 构建系统指令
        basics_part = "包含公司基本面回顾、" if self.with_basics else ""
        system_content = (
            f"你是一位专业的A股金融分析师。请根据提供的资料生成一份完整的中文在线推理提示。内容需包含：\n"
            f"1. {basics_part}最近新闻和数据的影响分析。\n"
            f"2. 归纳积极发展和潜在担忧（2-4个核心因素）。\n"
            f"3. 给出下一周股价预测（上涨/下跌/震荡）及专业理由。\n"
            f"字数 300-500 字，风格专业客观。"
        )

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_content},
                    {
                        "role": "user",
                        "content": user_content + "\n\n请生成完整的在线推理提示。",
                    },
                ],
                temperature=0.7,
                max_tokens=800,
                timeout=60,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logging.error(f"{OP_NAME} 运行异常: {e}")
            return f"在线提示生成失败: {str(e)}"

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        symbol = sample.get(self.symbol_key, "")
        text = sample.get(self.row_text_key, "")
        news = sample.get(self.news_key, [])

        if not symbol:
            sample[self.output_key] = "缺少股票代码"
            return sample

        sample[self.output_key] = self.get_all_prompts_online(symbol, text, news)
        return sample
