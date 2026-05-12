# data_juicer/ops/mapper/map_sentiment_label.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging

# FinGPT Benchmark 中的标准情感字典映射
SENTIMENT_DIC = {
    0: "negative",  # 负面
    1: "positive",  # 正面
    2: "neutral",  # 中性
    # 可扩展其他编码，例如：
    # -1: "negative",
    # 3: "very_positive",
}

OP_NAME = "map_sentiment_label_mapper"


@OPERATORS.register_module(OP_NAME)
class MapSentimentLabelMapper(Mapper):
    """将数字情感标签映射为可读的情感文本（如 "positive"、"negative"、"neutral"）。"""

    def __init__(
        self,
        input_key: str = "sentiment_label",  # 输入数字标签字段（支持多个常见名）
        output_key: str = "sentiment_text",  # 输出情感文本字段
        fallback_value: str = "unknown",  # 未知标签时的默认值
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.input_key_candidates = [input_key, "label", "sentiment", "sentiment_label"]
        self.output_key = output_key
        self.fallback_value = fallback_value
        logging.info(
            f"MapSentimentLabelMapper initialized: "
            f"input_candidates={self.input_key_candidates}, output_key={output_key}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        对单笔样本的情感数字标签进行映射。
        自动尝试多个常见字段名，找到第一个存在的就映射。
        """
        num_label = None
        for key in self.input_key_candidates:
            if key in sample:
                num_label = sample[key]
                break

        if num_label is None:
            logging.debug("No sentiment label field found, set fallback")
            sample[self.output_key] = "no label"
            return sample

        try:
            # 统一转成 int
            key = int(num_label)
            sentiment_text = SENTIMENT_DIC.get(key, self.fallback_value)
            sample[self.output_key] = sentiment_text
            logging.debug(f"Num label {num_label} → sentiment_text: {sentiment_text}")

        except (ValueError, TypeError):
            logging.warning(
                f"Invalid sentiment label type: {type(num_label)}, set fallback"
            )
            sample[self.output_key] = self.fallback_value

        return sample
