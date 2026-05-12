# data_juicer/ops/mapper/create_dataset_new.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging
import random

OP_NAME = "create_dataset_new_mapper"


@OPERATORS.register_module(OP_NAME)
class CreateDatasetNewMapper(Mapper):
    """根据股票代码分组创建 train/test 数据集，并可选添加基础提示。"""

    def __init__(
        self,
        symbol_key: str = "symbol",  # 股票代码字段
        text_key: str = "text",  # 内容字段（prompt 或新闻文本）
        dataset_type_key: str = "dataset_type",  # 输出类型字段（train/test）
        train_ratio: float = 0.8,  # 训练集比例
        with_basics: bool = True,  # 是否添加基础提示
        seed: int = 42,  # 随机种子，保证可复现
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.symbol_key = symbol_key
        self.text_key = text_key
        self.dataset_type_key = dataset_type_key
        self.train_ratio = train_ratio
        self.with_basics = with_basics
        self.seed = seed
        random.seed(seed)  # 固定种子
        logging.info(
            f"CreateDatasetNewMapper 初始化完成："
            f"symbol_key={symbol_key}, text_key={text_key}, "
            f"dataset_type_key={dataset_type_key}, train_ratio={train_ratio}, "
            f"with_basics={with_basics}, seed={seed}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        对单笔样本进行 train/test 拆分标记，并可选添加基础提示。
        注意：Data-Juicer 单条处理模式下，拆分是随机/固定种子决定（非全局统计）。
        真实全局拆分需在 pipeline 外或用 groupby 后处理。
        """
        symbol = sample.get(self.symbol_key, "")
        text = sample.get(self.text_key, "")

        if not symbol or not text:
            logging.debug("缺少 symbol 或 text，标记为 unknown")
            sample[self.dataset_type_key] = "unknown"
            return sample

        try:
            # 随机决定是 train 还是 test（固定种子，可复现）
            is_train = random.random() < self.train_ratio
            dataset_type = "train" if is_train else "test"
            sample[self.dataset_type_key] = dataset_type
            logging.debug(f"Symbol {symbol} → dataset_type: {dataset_type}")

            # with_basics=True 时添加基础提示（前缀）
            if self.with_basics:
                basic_prompt = (
                    f"股票代碼：{symbol}。你是专业的金融分析师，请分析以下内容：\n"
                )
                sample[self.text_key] = basic_prompt + text
                logging.debug("已添加基础提示到 text 字段")

        except Exception as e:
            logging.error(f"create_dataset_new 处理出错：{e}")
            sample[self.dataset_type_key] = "error"

        return sample
