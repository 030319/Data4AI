"""
FinRED Instruction Mapper

将 FinRED（金融关系抽取）数据集的原始格式转换为指令微调格式。

原始数据格式：
  - 句子文件：每行一个金融句子
  - 元组文件：每行一组用 ' | ' 分隔的关系三元组，每个三元组内部以 ' ; ' 分隔
    例如：head_entity ; relation ; tail_entity

迁移自：
  get_finred_dataset(sent_file, tup_file, with_orig, with_cls)
"""


from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "finred_instruction_mapper"


@OPERATORS.register_module(OP_NAME)
class FinredInstructionMapper(Mapper):
    """
    将 FinRED 金融关系抽取数据集转换为指令微调格式的 Mapper 算子。

    本算子读取样本中的原始句子和关系三元组，根据配置生成 instruction、
    input、output 三个字段，支持原始句子保留（with_orig）和分类任务
    格式（with_cls）两种扩展模式。

    原始三元组格式为：``head_entity ; relation ; tail_entity``
    多个三元组之间以 `` | `` 分隔。

    :param with_orig: 是否在样本中额外保留原始句子字段，默认 False。
    :param with_cls: 是否生成分类任务格式的 instruction/output，默认 False。
    :param sentence_key: 输入样本中存储原始句子的字段名，默认 ``text``。
    :param tuples_key: 输入样本中存储关系三元组原始字符串的字段名，
        默认 ``tuples``。
    :param instruction_key: 输出样本中 instruction 字段名，默认 ``instruction``。
    :param input_key: 输出样本中 input 字段名，默认 ``input``。
    :param output_key: 输出样本中 output 字段名，默认 ``output``。
    :param tuple_sep: 多个三元组之间的分隔符，默认 `` | ``。
    :param element_sep: 三元组内部各元素的分隔符，默认 `` ; ``。
    """

    def __init__(
        self,
        with_orig: bool = False,
        with_cls: bool = False,
        sentence_key: str = "text",
        tuples_key: str = "tuples",
        instruction_key: str = "instruction",
        input_key: str = "input",
        output_key: str = "output",
        tuple_sep: str = " | ",
        element_sep: str = " ; ",
        *args,
        **kwargs,
    ):
        """
        初始化 FinredInstructionMapper。

        :param with_orig: 是否额外输出原始句子字段，默认 False。
        :param with_cls: 是否以分类任务格式构造 instruction/output，默认 False。
        :param sentence_key: 输入样本中句子字段名，默认 'text'。
        :param tuples_key: 输入样本中三元组字段名，默认 'tuples'。
        :param instruction_key: 输出样本 instruction 字段名，默认 'instruction'。
        :param input_key: 输出样本 input 字段名，默认 'input'。
        :param output_key: 输出样本 output 字段名，默认 'output'。
        :param tuple_sep: 多元组分隔符，默认 ' | '。
        :param element_sep: 元组元素分隔符，默认 ' ; '。
        :param args: 额外位置参数。
        :param kwargs: 额外关键字参数。
        """
        super().__init__(*args, **kwargs)
        self.with_orig = with_orig
        self.with_cls = with_cls
        self.sentence_key = sentence_key
        self.tuples_key = tuples_key
        self.instruction_key = instruction_key
        self.input_key = input_key
        self.output_key = output_key
        self.tuple_sep = tuple_sep
        self.element_sep = element_sep

    def _parse_tuples(self, raw_tuples_str: str) -> list[list[str]]:
        """
        将原始三元组字符串解析为列表。

        :param raw_tuples_str: 原始三元组字符串，元组间以 tuple_sep 分隔，
            元素间以 element_sep 分隔。
        :return: 解析后的三元组列表，每个三元组是一个字符串列表。
        """
        raw_tuples = raw_tuples_str.strip().split(self.tuple_sep)
        tuples = [
            [elem.strip() for elem in tup.split(self.element_sep)]
            for tup in raw_tuples
            if tup.strip()
        ]
        return tuples

    def _build_instruction(self, sentence: str, tuples: list[list[str]]) -> dict:
        """
        根据句子和三元组列表构建指令数据。

        :param sentence: 输入金融句子。
        :param tuples: 解析后的关系三元组列表。
        :return: 包含 instruction、input、output 键的字典。
        """
        if self.with_cls:
            # 分类任务格式：判断给定三元组关系是否存在于句子中
            results = {}
            for tup in tuples:
                if len(tup) < 3:
                    continue
                head, relation, tail = tup[0], tup[1], tup[2]
                instruction = (
                    f'Given the sentence: "{sentence}", '
                    f'does the relation "{relation}" exist between '
                    f'"{head}" and "{tail}"? Answer yes or no.'
                )
                results = {
                    self.instruction_key: instruction,
                    self.input_key: sentence,
                    self.output_key: "yes",
                }
            # 若无有效三元组，使用默认格式
            if not results:
                results = {
                    self.instruction_key: (
                        "Extract all financial relation triples "
                        "from the following sentence."
                    ),
                    self.input_key: sentence,
                    self.output_key: "",
                }
            return results
        else:
            # 关系抽取任务格式：从句子中抽取所有关系三元组
            formatted_tuples = []
            for tup in tuples:
                if len(tup) >= 3:
                    formatted_tuples.append(f"({tup[0]}, {tup[1]}, {tup[2]})")
            output_str = "; ".join(formatted_tuples)
            return {
                self.instruction_key: (
                    "Extract all financial relation triples "
                    "from the following sentence. "
                    "Format: (head_entity, relation, tail_entity)"
                ),
                self.input_key: sentence,
                self.output_key: output_str,
            }

    def process_single(self, sample: dict) -> dict:
        """
        处理单个样本，将其转换为指令微调格式。

        :param sample: 输入样本字典，需包含 sentence_key 和 tuples_key 字段。
        :return: 转换后的样本字典，包含 instruction_key、input_key、
            output_key 字段，以及可选的原始句子字段。
        """
        sentence = sample.get(self.sentence_key, "")
        raw_tuples = sample.get(self.tuples_key, "")

        # 解析三元组
        tuples = self._parse_tuples(str(raw_tuples))

        # 构建指令数据
        instruction_data = self._build_instruction(sentence, tuples)

        # 更新样本字段
        sample[self.instruction_key] = instruction_data[self.instruction_key]
        sample[self.input_key] = instruction_data[self.input_key]
        sample[self.output_key] = instruction_data[self.output_key]

        # 若 with_orig=True，额外保留原始句子
        if self.with_orig:
            sample["original_text"] = sentence

        return sample
