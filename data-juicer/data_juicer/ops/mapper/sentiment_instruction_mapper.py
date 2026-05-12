"""
Sentiment Instruction Mapper

用于金融情感分析数据集的指令重构 Mapper 算子，来源于 FinGPT 项目。

原始逻辑（map_func）：
  1. 从 instruction 字段中提取文本类型（tweet / news）
  2. 从 chatgpt_templates 中随机选取模板，填充 {type} 占位符
  3. 将原始 output 归一化为 positive / negative / neutral 三分类
  4. 追加随机打乱顺序的选项字符串（negative/positive → 随机顺序）
  5. 写回 instruction 和 output 字段

迁移自：map_func(feature) in FinGPT sentiment dataset processing
来源项目：https://github.com/AI4Finance-Foundation/FinGPT
"""

import random
import re

from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "sentiment_instruction_mapper"

# FinGPT 原始 chatgpt_templates 列表
_DEFAULT_CHATGPT_TEMPLATES = [
    "What is the sentiment of this {type}? Please choose an answer from "
    "{{negative/neutral/positive}}.",
    "What is the sentiment of this {type}? Please choose an answer from "
    "{{negative/neutral/positive}}. "
    "When calculating the sentiment, please be aware that "
    "the {type} may contain strong language.",
    "Analyze the sentiment of this {type}, then select the most appropriate "
    "sentiment from {{negative/neutral/positive}} and return the answer.",
    "Based on the provided {type}, identify the sentiment as one of "
    "{{negative/neutral/positive}}. Do not add any explanation.",
    "Please identify the sentiment expressed in the following {type}, "
    "choosing from the sentiments {{negative/neutral/positive}}.",
    "Determine the overall sentiment conveyed in the {type} by selecting "
    "one of the following sentiments: {{negative/neutral/positive}}.",
    "In the context of finance, what is the sentiment of this {type}? "
    "Please choose an answer from {{negative/neutral/positive}}.",
    "For the {type} text given, what is its sentiment? "
    "Respond with {{negative/neutral/positive}}.",
    "Evaluate the {type} and express the sentiment as {{negative/neutral/positive}}.",
    "What is the overall sentiment expressed in the {type}? "
    "Classify it as {{negative/neutral/positive}}.",
]


@OPERATORS.register_module(OP_NAME)
class SentimentInstructionMapper(Mapper):
    """
    金融情感分析数据集的指令重构 Mapper 算子（来源于 FinGPT）。

    本算子完成以下三步处理：

    1. **类型提取**：从 ``instruction_key`` 字段中用正则匹配文本类型
       （默认匹配 ``tweet`` 或 ``news``），若未匹配则使用 ``fallback_type``。

    2. **指令重构**：从模板列表随机选取一条，以提取到的类型填充
       ``{type}`` 占位符，再追加随机打乱顺序的情感选项。

    3. **标签归一化**：将原始 ``output_key`` 字段内容归一化为
       ``positive`` / ``negative`` / ``neutral`` 三类之一。

    示例：

    .. code-block:: text

        输入 instruction: "What is the sentiment of this tweet? ..."
        输入 output:      "The sentiment is positive."

        输出 instruction: "Analyze the sentiment of this tweet, then select
                           the most appropriate sentiment from
                           {negative/neutral/positive} and return the answer.
                           \\nOptions: positive, negative"
        输出 output:      "positive"

    :param instruction_key: 存储原始指令的字段名，默认 ``instruction``。
    :param output_key: 存储原始输出/标签的字段名，默认 ``output``。
    :param type_pattern: 从 instruction 中提取文本类型的正则表达式，
        默认 ``tweet|news``。
    :param fallback_type: 正则未匹配时使用的默认类型，默认 ``news``。
    :param options_str: 情感选项原始字符串，以 ``options_sep`` 分隔，
        默认 ``negative/positive``。
    :param options_sep: 选项输入分隔符，默认 ``/``。
    :param options_join: 选项输出拼接符，默认 ``, ``。
    :param sentiment_positive_keywords: 判定为正面情感的关键词列表，
        默认 ``['positive']``。
    :param sentiment_negative_keywords: 判定为负面情感的关键词列表，
        默认 ``['negative']``。
    :param neutral_label: 无法判定时的默认标签，默认 ``neutral``。
    :param templates: 自定义模板列表；None 表示使用内置 FinGPT 模板。
    :param seed: 随机种子，None 表示不固定，默认 None。
    """

    def __init__(
        self,
        instruction_key: str = "instruction",
        output_key: str = "output",
        type_pattern: str = r"tweet|news",
        fallback_type: str = "news",
        options_str: str = "negative/positive",
        options_sep: str = "/",
        options_join: str = ", ",
        sentiment_positive_keywords=None,
        sentiment_negative_keywords=None,
        neutral_label: str = "neutral",
        templates=None,
        seed=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.instruction_key = instruction_key
        self.output_key = output_key
        self.type_pattern = type_pattern
        self.fallback_type = fallback_type
        self.options_str = options_str
        self.options_sep = options_sep
        self.options_join = options_join
        self.sentiment_positive_kws = (
            sentiment_positive_keywords
            if sentiment_positive_keywords is not None
            else ["positive"]
        )
        self.sentiment_negative_kws = (
            sentiment_negative_keywords
            if sentiment_negative_keywords is not None
            else ["negative"]
        )
        self.neutral_label = neutral_label
        self.templates = (
            templates if templates is not None else _DEFAULT_CHATGPT_TEMPLATES
        )
        self._rng = random.Random(seed) if seed is not None else random

    def _extract_type(self, instruction: str) -> str:
        """
        用正则从 instruction 中提取文本类型（如 tweet / news）。

        :param instruction: 原始指令字符串。
        :return: 匹配到的类型字符串，未匹配则返回 fallback_type。
        """
        match = re.search(self.type_pattern, instruction, re.IGNORECASE)
        return match.group().lower() if match else self.fallback_type

    def _shuffle_options(self) -> str:
        """
        将 options_str 按 options_sep 拆分后随机打乱，以 options_join 拼接。

        :return: 打乱后的选项字符串。
        """
        opts = [
            o.strip() for o in self.options_str.split(self.options_sep) if o.strip()
        ]
        self._rng.shuffle(opts)
        return self.options_join.join(opts)

    def _normalize_sentiment(self, raw_output: str) -> str:
        """
        将原始输出归一化为 positive / negative / neutral。

        :param raw_output: 原始输出字符串。
        :return: 归一化后的情感标签。
        """
        text = raw_output.lower()
        for kw in self.sentiment_positive_kws:
            if kw.lower() in text:
                return "positive"
        for kw in self.sentiment_negative_kws:
            if kw.lower() in text:
                return "negative"
        return self.neutral_label

    def _build_instruction(self, text_type: str) -> str:
        """
        随机选取模板，填充类型，追加打乱后的选项。

        :param text_type: 文本类型（如 tweet / news）。
        :return: 构建完成的指令字符串。
        """
        template = self._rng.choice(self.templates)
        instruction = template.format(type=text_type)
        options = self._shuffle_options()
        return f"{instruction}\nOptions: {options}"

    def process_single(self, sample: dict) -> dict:
        """
        处理单个样本，重构 instruction 并归一化 output。

        :param sample: 输入样本字典，需包含 instruction_key 和 output_key。
        :return: 更新后的样本字典，instruction_key 和 output_key 已重写。
        """
        raw_instruction = sample.get(self.instruction_key, "")
        raw_output = sample.get(self.output_key, "")

        text_type = self._extract_type(raw_instruction)
        sample[self.instruction_key] = self._build_instruction(text_type)
        sample[self.output_key] = self._normalize_sentiment(raw_output)

        return sample
