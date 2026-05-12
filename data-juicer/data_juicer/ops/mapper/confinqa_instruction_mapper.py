"""
ConFinQA Instruction Mapper

将 ConFinQA（金融多轮对话问答）数据集的原始格式转换为指令微调格式。

原始数据格式（JSON）：
  每个 sample 包含 annotation 字段，结构如下：
    - amt_pre_text:    表格前的段落文本
    - amt_post_text:   表格后的段落文本
    - amt_table:       HTML 格式的金融数据表格
    - dialogue_break:  多轮对话问题列表
    - exe_ans_list:    每轮问题的参考答案列表
    - turn_ind:        当前目标轮次索引

构造逻辑：
  context = pre_text + table + post_text
          + 历史 Q&A（turn 0 .. turn_ind-1）
          + 当前问题（turn_ind）
  output  = exe_ans_list[turn_ind]

迁移自：
  get_confinqa_dataset(json_file)
"""


from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "confinqa_instruction_mapper"

_DEFAULT_INSTRUCTION = (
    "Read the following texts and table with financial data from an S&P 500 "
    "earnings report carefully. "
    "Based on the question-answer history (if provided), answer the last question. "
    "The answer may require mathematical calculation based on the data provided.\n"
)


@OPERATORS.register_module(OP_NAME)
class ConfinqaInstructionMapper(Mapper):
    """
    将 ConFinQA 金融多轮问答数据集转换为指令微调格式的 Mapper 算子。

    本算子处理含有 ``annotation`` 字段的样本，拼接财报文本、HTML 表格、
    历史对话轮次，构建多轮对话上下文，并输出当前轮次的参考答案。

    输入样本字段（annotation 子字段）说明：

    * ``amt_pre_text``   — 表格前段落文本
    * ``amt_post_text``  — 表格后段落文本
    * ``amt_table``      — HTML 格式金融数据表格
    * ``dialogue_break`` — 多轮对话问题列表
    * ``exe_ans_list``   — 每轮问题的参考答案列表
    * ``turn_ind``       — 当前目标轮次索引（int）

    输出样本新增字段：

    * ``instruction``  — 任务指令（固定文本，可通过参数覆盖）
    * ``input``        — 拼接后的多轮对话上下文
    * ``output``       — 当前轮次答案字符串

    :param annotation_key: 样本中 annotation 字典所在的字段名，默认 ``annotation``。
    :param pre_text_key: annotation 内前置文本字段名，默认 ``amt_pre_text``。
    :param post_text_key: annotation 内后置文本字段名，默认 ``amt_post_text``。
    :param table_key: annotation 内表格字段名，默认 ``amt_table``。
    :param questions_key: annotation 内问题列表字段名，默认 ``dialogue_break``。
    :param answers_key: annotation 内答案列表字段名，默认 ``exe_ans_list``。
    :param turn_ind_key: annotation 内目标轮次索引字段名，默认 ``turn_ind``。
    :param instruction_key: 输出样本 instruction 字段名，默认 ``instruction``。
    :param input_key: 输出样本 input 字段名，默认 ``input``。
    :param output_key: 输出样本 output 字段名，默认 ``output``。
    :param custom_instruction: 自定义任务指令字符串；若为 None 则使用默认指令。
    :param empty_table_placeholder: 空单元格 ``<td></td>`` 的替换内容，默认 ``-``。
    """

    def __init__(
        self,
        annotation_key: str = "annotation",
        pre_text_key: str = "amt_pre_text",
        post_text_key: str = "amt_post_text",
        table_key: str = "amt_table",
        questions_key: str = "dialogue_break",
        answers_key: str = "exe_ans_list",
        turn_ind_key: str = "turn_ind",
        instruction_key: str = "instruction",
        input_key: str = "input",
        output_key: str = "output",
        custom_instruction: str | None = None,
        empty_table_placeholder: str = "-",
        *args,
        **kwargs,
    ):
        """
        初始化 ConfinqaInstructionMapper。

        :param annotation_key: 样本中 annotation 字典字段名，默认 'annotation'。
        :param pre_text_key: 前置文本字段名，默认 'amt_pre_text'。
        :param post_text_key: 后置文本字段名，默认 'amt_post_text'。
        :param table_key: 表格字段名，默认 'amt_table'。
        :param questions_key: 问题列表字段名，默认 'dialogue_break'。
        :param answers_key: 答案列表字段名，默认 'exe_ans_list'。
        :param turn_ind_key: 目标轮次索引字段名，默认 'turn_ind'。
        :param instruction_key: 输出 instruction 字段名，默认 'instruction'。
        :param input_key: 输出 input 字段名，默认 'input'。
        :param output_key: 输出 output 字段名，默认 'output'。
        :param custom_instruction: 自定义指令字符串，None 表示使用默认指令。
        :param empty_table_placeholder: 空 <td> 的替换字符，默认 '-'。
        :param args: 额外位置参数。
        :param kwargs: 额外关键字参数。
        """
        super().__init__(*args, **kwargs)
        self.annotation_key = annotation_key
        self.pre_text_key = pre_text_key
        self.post_text_key = post_text_key
        self.table_key = table_key
        self.questions_key = questions_key
        self.answers_key = answers_key
        self.turn_ind_key = turn_ind_key
        self.instruction_key = instruction_key
        self.input_key = input_key
        self.output_key = output_key
        self.instruction = (
            custom_instruction
            if custom_instruction is not None
            else _DEFAULT_INSTRUCTION
        )
        self.empty_table_placeholder = empty_table_placeholder

    def _clean_table(self, table_html: str) -> str:
        """
        清洗 HTML 表格：将空单元格替换为占位符。

        :param table_html: 原始 HTML 表格字符串。
        :return: 清洗后的表格字符串。
        """
        return table_html.replace(
            "<td></td>",
            f"<td>{self.empty_table_placeholder}</td>",
        )

    def _build_context(
        self,
        pre_text: str,
        table: str,
        post_text: str,
        questions: list[str],
        answers: list,
        turn_ind: int,
    ) -> str:
        """
        拼接多轮对话上下文。

        结构为：
          {pre_text} {table} {post_text}\\n
          Question: {q0}\\nAnswer: {a0}\\n   (历史轮次，共 turn_ind 轮)
          Question: {q_turn_ind}\\n           (当前目标问题)

        :param pre_text: 表格前段落文本。
        :param table: 已清洗的 HTML 表格。
        :param post_text: 表格后段落文本。
        :param questions: 全部问题列表。
        :param answers: 全部答案列表。
        :param turn_ind: 当前目标轮次索引。
        :return: 拼接完成的上下文字符串。
        """
        context = f"{pre_text} {table} {post_text}\n"
        for i in range(turn_ind):
            if i < len(questions):
                context += f"Question: {questions[i]}\n"
            if i < len(answers):
                context += f"Answer: {answers[i]}\n"
        if turn_ind < len(questions):
            context += f"Question: {questions[turn_ind]}\n"
        return context

    def process_single(self, sample: dict) -> dict:
        """
        处理单个样本，提取 annotation 并构建指令微调数据。

        :param sample: 输入样本字典，需包含 annotation_key 指向的 annotation 字典。
        :return: 更新后的样本字典，新增 instruction_key、input_key、output_key 字段。
        :raises KeyError: 若 annotation 中缺少必要字段。
        :raises IndexError: 若 turn_ind 超出问题/答案列表范围。
        """
        annos = sample.get(self.annotation_key, {})

        pre_text = annos.get(self.pre_text_key, "")
        post_text = annos.get(self.post_text_key, "")
        raw_table = annos.get(self.table_key, "")
        table = self._clean_table(raw_table)

        questions: list[str] = annos.get(self.questions_key, [])
        answers: list = annos.get(self.answers_key, [])
        turn_ind: int = int(annos.get(self.turn_ind_key, 0))

        context = self._build_context(
            pre_text, table, post_text, questions, answers, turn_ind
        )

        sample[self.instruction_key] = self.instruction
        sample[self.input_key] = context
        sample[self.output_key] = (
            str(answers[turn_ind]) if answers and turn_ind < len(answers) else ""
        )

        return sample
