from data_juicer.ops.base_op import OPERATORS, Filter
from typing import Dict, Any
import logging
from openai import OpenAI

OP_NAME = "finance_domain_filter"


@OPERATORS.register_module(OP_NAME)
class FinanceDomainFilter(Filter):
    """金融领域数据筛选算子：结合关键词搜索与大模型语义判定。"""

    def __init__(
        self,
        text_key: str = "text",
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        threshold: float = 0.5,
        **kwargs,
    ):
        # 显式初始化父类
        super().__init__(**kwargs)
        self.text_key = text_key
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.threshold = threshold

        if not hasattr(self, "stats_key"):
            self.stats_key = "__dj__stats__." + OP_NAME

        self.finance_keywords = [
            "股票",
            "行情",
            "财报",
            "营收",
            "净利润",
            "牛市",
            "熊市",
            "利息",
            "投资",
            "美联储",
        ]
        self.client = None
        logging.info(f"[{OP_NAME}] 初始化完成，stats_key 设置为: {self.stats_key}")

    def _get_client(self):
        if self.client is None:
            self.client = OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self.client

    def compute_stats_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """打分逻辑"""
        text = sample.get(self.text_key, "")
        score = 0.0

        # 1. 关键词粗筛
        if any(kw in text for kw in self.finance_keywords):
            score += 0.3

        # 2. LLM 判定
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "判定文本是否属于金融/财经领域。是回复1，否回复0。",
                    },
                    {"role": "user", "content": text},
                ],
                max_tokens=2,
                temperature=0,
            )
            if "1" in response.choices[0].message.content:
                score += 0.7
        except Exception as e:
            logging.error(f"API Error: {e}")

        # 写入分数
        sample[self.stats_key] = score
        return sample

    def process_single(self, sample: Dict[str, Any]) -> bool:
        """过滤逻辑"""
        # 确保从 stats_key 中读取分数进行比较
        cur_score = sample.get(self.stats_key, 0.0)
        return cur_score >= self.threshold
