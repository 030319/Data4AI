# data_juicer/ops/mapper/map_bin_label.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any, Union
import logging
import math

OP_NAME = "map_bin_label_mapper"


@OPERATORS.register_module(OP_NAME)
class MapBinLabelMapper(Mapper):
    """将收益率或分箱标签映射为可读的预测文本（如 "Up by 3%"、"Down by 5%"、"Flat"）。"""

    def __init__(
        self,
        input_key: str = "returns",  # 输入字段：returns 或 bin_label
        output_key: str = "prediction_text",  # 输出预测文本字段
        use_bin_label: bool = False,  # 是否优先使用 bin_label（如果已有）
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.input_key = input_key
        self.output_key = output_key
        self.use_bin_label = use_bin_label
        logging.info(
            f"MapBinLabelMapper initialized: "
            f"input_key={input_key}, output_key={output_key}, use_bin_label={use_bin_label}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        对单笔样本进行标签映射。
        优先级：如果 use_bin_label=True 且有 bin_label，则用它；
        否则用 returns 重新计算。
        """
        # 尝试获取已有 bin_label（如果启用）
        if self.use_bin_label:
            bin_lb = sample.get("bin_label")
            if bin_lb is not None:
                sample[self.output_key] = self._map_from_bin_label(bin_lb)
                return sample

        # 默认使用 returns 计算
        ret = sample.get(self.input_key)
        if ret is None or not isinstance(ret, (int, float)):
            logging.debug(f"No valid '{self.input_key}' field, skip mapping")
            sample[self.output_key] = "Unknown"
            return sample

        try:
            prediction_text = self._map_from_returns(ret)
            sample[self.output_key] = prediction_text
            logging.debug(f"Return {ret} → prediction_text: {prediction_text}")

        except Exception as e:
            logging.error(f"Error in map_bin_label: {e}")
            sample[self.output_key] = "Error"

        return sample

    def _map_from_returns(self, ret: Union[float, int]) -> str:
        """FinGPT 原版 map_bin_label 逻辑（基于 returns）"""
        if ret == 0:
            return "Flat"

        direction = "Up" if ret >= 0 else "Down"
        pct = math.ceil(abs(100 * ret))  # 向上取整，如 2.3% → 3
        return f"{direction} by {pct}%"

    def _map_from_bin_label(self, bin_lb: str) -> str:
        """如果已有 bin_label，可选映射为预测文本（可扩展）"""
        # 示例：如果 bin_lb 是 "positive" → "Up by X%"，但原 FinGPT 没这个逻辑
        # 这里简单返回原 bin_lb，或自定义
        return f"Predicted: {bin_lb.capitalize()}"
