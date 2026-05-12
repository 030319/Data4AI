"""
Options Shuffle Mapper

将样本中以分隔符（默认 '/'）拼接的选项字符串随机打乱顺序，
重新以输出分隔符（默认 ', '）拼接，用于多选题选项顺序增强。

原始逻辑：
    options = ops_str.split('/')
    random.shuffle(options)
    return ", ".join(options)

迁移自：option_list(ops_str)
"""

import random

from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "options_shuffle_mapper"


@OPERATORS.register_module(OP_NAME)
class OptionsShuffleMapper(Mapper):
    """
    对样本中选项字符串的顺序进行随机打乱的 Mapper 算子。

    本算子将指定字段中以 ``input_sep`` 分隔的多个选项随机重排，
    再以 ``output_sep`` 拼接后写回（或写入新字段），适用于多选题
    数据增强场景，防止模型学习到选项的位置偏差。

    示例：

    .. code-block:: text

        输入：  "Paris/London/Berlin/Tokyo"
        输出：  "Berlin, Tokyo, Paris, London"  （顺序随机）

    :param options_key: 存储选项字符串的字段名，默认 ``text``。
    :param output_key: 写回结果的字段名；若为 None 则原地覆盖
        ``options_key``，默认 None。
    :param input_sep: 输入选项之间的分隔符，默认 ``/``。
    :param output_sep: 输出选项之间的分隔符，默认 ``, ``。
    :param seed: 随机种子，None 表示不固定，默认 None。
    :param strip_options: 是否对每个选项两端做 strip() 处理，
        默认 True。
    :param skip_single: 仅有一个选项时是否跳过（不做任何变换），
        默认 False。
    """

    def __init__(
        self,
        options_key: str = "text",
        output_key: str | None = None,
        input_sep: str = "/",
        output_sep: str = ", ",
        seed: int | None = None,
        strip_options: bool = True,
        skip_single: bool = False,
        *args,
        **kwargs,
    ):
        """
        初始化 OptionsShuffleMapper。

        :param options_key: 选项字符串所在字段名，默认 'text'。
        :param output_key: 结果写入字段名；None 表示原地覆盖，默认 None。
        :param input_sep: 输入分隔符，默认 '/'。
        :param output_sep: 输出拼接分隔符，默认 ', '。
        :param seed: 随机种子，默认 None（不固定）。
        :param strip_options: 是否对选项做 strip()，默认 True。
        :param skip_single: 单选项时是否跳过打乱，默认 False。
        :param args: 额外位置参数。
        :param kwargs: 额外关键字参数。
        """
        super().__init__(*args, **kwargs)
        self.options_key = options_key
        self.output_key = output_key if output_key is not None else options_key
        self.input_sep = input_sep
        self.output_sep = output_sep
        self.seed = seed
        self.strip_options = strip_options
        self.skip_single = skip_single

        # 固定种子时使用独立 Random 实例，避免污染全局状态
        self._rng = random.Random(seed) if seed is not None else random

    def _shuffle_options(self, ops_str: str) -> str:
        """
        将选项字符串拆分、打乱、重新拼接。

        :param ops_str: 原始选项字符串，选项间以 input_sep 分隔。
        :return: 打乱后以 output_sep 拼接的字符串。
        """
        options: list[str] = ops_str.split(self.input_sep)

        if self.strip_options:
            options = [opt.strip() for opt in options]

        # 过滤空字符串（连续分隔符产生的空项）
        options = [opt for opt in options if opt]

        if self.skip_single and len(options) <= 1:
            return ops_str

        self._rng.shuffle(options)
        return self.output_sep.join(options)

    def process_single(self, sample: dict) -> dict:
        """
        处理单个样本，对选项字段进行随机打乱。

        :param sample: 输入样本字典，需包含 options_key 字段。
        :return: 更新后的样本字典，output_key 字段为打乱后的选项字符串。
        """
        ops_str = sample.get(self.options_key, "")
        if ops_str:
            sample[self.output_key] = self._shuffle_options(str(ops_str))
        return sample
