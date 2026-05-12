# data_juicer/ops/mapper/sample_news.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging
import random  # 用于随机采样

OP_NAME = "sample_news_mapper"


@OPERATORS.register_module(OP_NAME)
class SampleNewsMapper(Mapper):
    """从新闻列表中随机采样指定数量的新闻条目。"""

    def __init__(
        self,
        news_key: str = "news",  # 输入新闻列表字段名
        output_key: str = "sampled_news",  # 输出采样后新闻字段名
        sample_k: int = 5,  # 默认采样数量
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.news_key = news_key
        self.output_key = output_key
        self.sample_k = sample_k
        logging.info(
            f"SampleNewsMapper initialized: "
            f"news_key={news_key}, output_key={output_key}, sample_k={sample_k}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        对单笔样本的新闻列表进行随机采样。
        支持 news 为 list[str] 或 list[dict]（自动取 text 或 str()）。
        """
        news_list = sample.get(self.news_key, [])
        if not news_list:
            logging.debug(f"No '{self.news_key}' field or empty list, skip sampling")
            sample[self.output_key] = []
            return sample

        try:
            # 统一转为 list[str]
            if isinstance(news_list[0], dict):
                news_texts = [item.get("text", str(item)) for item in news_list]
            else:
                news_texts = [str(item) for item in news_list]

            # 随机采样（无放回）
            if len(news_texts) <= self.sample_k:
                sampled = news_texts
            else:
                sampled = random.sample(news_texts, self.sample_k)

            sample[self.output_key] = sampled
            logging.debug(f"Sampled {len(sampled)} news items from {len(news_texts)}")

        except Exception as e:
            logging.error(f"Error in sample_news: {e}, set empty list")
            sample[self.output_key] = []

        return sample
