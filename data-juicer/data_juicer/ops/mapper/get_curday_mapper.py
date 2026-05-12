from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
from datetime import datetime
import logging

OP_NAME = "get_curday_mapper"


@OPERATORS.register_module(OP_NAME)
class GetCurdayMapper(Mapper):
    """获取当前日期并添加到数据行中的算子。"""

    def __init__(
        self,
        output_key: str = "curday",  # 输出日期字段名
        date_format: str = "%Y-%m-%d",  # 日期格式
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.output_key = output_key
        self.date_format = date_format
        logging.info(f"[{OP_NAME}] 初始化完成。格式: {date_format}")

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        为样本添加当前日期字符串。
        """
        # 获取当前系统日期
        today_str = datetime.now().strftime(self.date_format)

        # 将日期写入指定的输出字段
        sample[self.output_key] = today_str

        return sample
