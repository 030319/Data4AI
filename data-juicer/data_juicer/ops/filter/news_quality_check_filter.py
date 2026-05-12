from data_juicer.ops.base_op import OPERATORS, Filter
from data_juicer.utils.constant import Fields
from typing import Union, List, Dict
from jsonargparse.typing import PositiveFloat
import logging

OP_NAME = "news_quality_check_filter"


@OPERATORS.register_module(OP_NAME)
class NewsQualityCheckFilter(Filter):
    """檢查單條新聞是否與前 N 條新聞重複度過高（字符級 Jaccard）。"""

    def __init__(
        self,
        text_key: str = "text",
        previous_news_key: str = "previous_news",
        repeat_rate: PositiveFloat = 0.6,  # 重複率閾值，>= 此值視為重複
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.text_key = text_key
        self.previous_news_key = previous_news_key
        self.repeat_rate = repeat_rate
        logging.info(
            f"NewsQualityCheckFilter initialized: repeat_rate={repeat_rate}, "
            f"text_key={text_key}, previous_news_key={previous_news_key}"
        )

    def compute_stats_single(self, sample: Dict) -> Dict:
        if Fields.stats not in sample:
            sample[Fields.stats] = {}
        return sample

    def process_single(self, sample: Dict) -> bool:
        """
        返回 True → 保留該樣本（新聞質量OK）
        返回 False → 過濾掉該樣本（重複率過高或空）
        """
        # 取當前新聞文本
        current_news = sample.get(self.text_key, "")

        # 處理成字符串（如果原本是 list，自動 join）
        if isinstance(current_news, list):
            current_text = " ".join(str(item) for item in current_news)
        else:
            current_text = str(current_news)

        current_text = current_text.strip()
        if not current_text:
            logging.debug("Empty text, filtered out")
            return False

        # 取歷史新聞列表
        previous_news: Union[List, None] = sample.get(self.previous_news_key, None)
        if not previous_news or not isinstance(previous_news, list):
            logging.debug("No previous news or invalid type, passed")
            return True

        max_rate = 0.0
        current_set = set(current_text.replace(" ", ""))

        for prev_item in previous_news:
            # 處理歷史每項（可能是 str、list 或 dict）
            if isinstance(prev_item, list):
                prev_text = " ".join(str(x) for x in prev_item)
            elif isinstance(prev_item, dict):
                prev_text = str(prev_item.get(self.text_key, ""))
            else:
                prev_text = str(prev_item)

            prev_text = prev_text.strip()
            if not prev_text:
                continue

            prev_set = set(prev_text.replace(" ", ""))
            intersection = len(current_set & prev_set)
            union = len(current_set | prev_set)
            rate = intersection / union if union > 0 else 0.0

            if rate > max_rate:
                max_rate = rate

        # 記錄最高重複率（存到 stats 裡，方便後續查看）
        if Fields.stats not in sample:
            sample[Fields.stats] = {}
        sample[Fields.stats]["max_news_repeat_rate"] = round(max_rate, 4)

        # 判斷是否保留
        is_ok = max_rate < self.repeat_rate
        logging.debug(
            f"Max repeat rate: {max_rate:.4f}, threshold: {self.repeat_rate}, "
            f"keep: {is_ok}"
        )

        return is_ok
