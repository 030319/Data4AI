# data_juicer/ops/mapper/return_transform.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any, Union
import logging
import math  # 用于 math.ceil

OP_NAME = "return_transform_mapper"


@OPERATORS.register_module(OP_NAME)
class ReturnTransformMapper(Mapper):
    """将连续收益率转换为中文涨跌标签（如 "涨3"、"跌5+"、"平"）。"""

    def __init__(
        self,
        returns_key: str = "returns",  # 输入收益率字段
        output_key: str = "bin_label",  # 输出中文标签字段
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.returns_key = returns_key
        self.output_key = output_key
        logging.info(
            f"ReturnTransformMapper initialized: "
            f"returns_key={returns_key}, output_key={output_key}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        对单笔样本进行收益率中文标签转换。
        支持 returns 为 float 或 list[float]。
        """
        returns = sample.get(self.returns_key)
        if returns is None:
            logging.debug(f"No '{self.returns_key}' field found, skip transform")
            sample[self.output_key] = None
            return sample

        try:
            if isinstance(returns, (int, float)):
                # 单个数值
                label = self._transform_single(returns)
                sample[self.output_key] = label
                logging.debug(f"Single return {returns} → label: {label}")

            elif isinstance(returns, list):
                # 列表 → 逐个转换
                labels = []
                for ret in returns:
                    if isinstance(ret, (int, float)):
                        labels.append(self._transform_single(ret))
                    else:
                        labels.append(None)
                sample[self.output_key] = labels
                logging.debug(f"List returns → labels: {labels}")

            else:
                logging.warning(f"Unsupported returns type: {type(returns)}, skip")
                sample[self.output_key] = None

        except Exception as e:
            logging.error(
                f"Error in return_transform: {e}, sample skipped for this field"
            )
            sample[self.output_key] = None

        return sample

    def _transform_single(self, ret: Union[float, int]) -> str:
        """FinGPT 原版 return_transform 逻辑"""
        if ret == 0:
            return "平"

        up_down = "涨" if ret >= 0 else "跌"
        integer = math.ceil(abs(100 * ret))  # 向上取整，如 2.3% → 3
        if integer <= 5:
            return up_down + str(integer)
        else:
            return up_down + "5+"
