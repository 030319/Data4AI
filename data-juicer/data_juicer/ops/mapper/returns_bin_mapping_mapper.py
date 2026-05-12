# data_juicer/ops/mapper/returns_bin_mapping.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging


try:
    from FinGPT_Forecaster.data import bin_mapping
except ImportError:

    def bin_mapping(ret: float) -> str:
        """簡單的收益率分箱邏輯（可根據需求自訂）"""
        if ret <= -0.10:
            return "strong_negative"
        elif -0.10 < ret <= -0.05:
            return "negative"
        elif -0.05 < ret <= -0.01:
            return "mild_negative"
        elif -0.01 < ret <= 0.01:
            return "neutral"
        elif 0.01 < ret <= 0.05:
            return "mild_positive"
        elif 0.05 < ret <= 0.10:
            return "positive"
        else:
            return "strong_positive"


OP_NAME = "returns_bin_mapping_mapper"


@OPERATORS.register_module(OP_NAME)
class ReturnsBinMappingMapper(Mapper):
    """將連續收益率轉換為分類標籤（bin label）。"""

    def __init__(
        self,
        returns_key: str = "returns",  # 收益率欄位名稱
        output_key: str = "bin_label",  # 輸出分箱標籤欄位名稱
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.returns_key = returns_key
        self.output_key = output_key
        logging.info(
            f"ReturnsBinMappingMapper initialized: "
            f"returns_key={returns_key}, output_key={output_key}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        對單筆樣本進行收益率分箱。
        - 如果 returns 是 float → 直接分箱
        - 如果 returns 是 list[float] → 逐個分箱，返回 list[str]
        """
        returns = sample.get(self.returns_key, None)
        if returns is None:
            logging.debug(f"No '{self.returns_key}' field, skip bin mapping")
            sample[self.output_key] = None
            return sample

        if isinstance(returns, (int, float)):
            # 單一收益率
            bin_label = bin_mapping(returns)
            sample[self.output_key] = bin_label

        elif isinstance(returns, list):
            # 多個收益率 → 逐個分箱
            bin_labels = []
            for ret in returns:
                if isinstance(ret, (int, float)):
                    bin_labels.append(bin_mapping(ret))
                else:
                    bin_labels.append(None)  # 非數值跳過或標記
            sample[self.output_key] = bin_labels

        else:
            logging.warning(f"Unsupported returns type: {type(returns)}, skip")
            sample[self.output_key] = None

        return sample
