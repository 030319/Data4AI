# data_juicer/ops/mapper/get_instruction.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any
import logging

OP_NAME = "get_instruction_mapper"


@OPERATORS.register_module(OP_NAME)
class GetInstructionMapper(Mapper):
    """为关系抽取任务生成结构化的指令（instruction）。"""

    def __init__(
        self,
        sentence_key: str = "sentence",  # 句子字段
        tuples_key: str = "tuples",  # 关系三元组模板字段（list of tuples）
        output_key: str = "instruction",  # 输出指令字段
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.sentence_key = sentence_key
        self.tuples_key = tuples_key
        self.output_key = output_key
        logging.info(
            f"GetInstructionMapper 初始化完成："
            f"sentence_key={sentence_key}, tuples_key={tuples_key}, output_key={output_key}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        根据句子和关系模板生成关系抽取指令。
        指令格式模仿 FinGPT Benchmark 的 get_instruction 逻辑。
        """
        sentence = sample.get(self.sentence_key, "")
        tuples_list = sample.get(self.tuples_key, [])  # 预期 list[Tuple[str, str, str]]

        if not sentence:
            logging.debug("缺少 sentence，设置空指令")
            sample[self.output_key] = "無句子"
            return sample

        try:
            instruction = "以下句子中包含以下關係：\n"

            # 列出所有已知关系模板
            for tup in tuples_list:
                if isinstance(tup, (list, tuple)) and len(tup) == 3:
                    subj, rel, obj = tup
                    instruction += f"- {subj} → {rel} → {obj}\n"
                else:
                    # 容错：非标准格式直接字符串化
                    instruction += f"- {tup}\n"

            instruction += (
                "\n請從句子中抽取所有符合上述關係的三元組，並以列表格式返回：\n"
            )
            instruction += f"句子：{sentence}\n"
            instruction += (
                "回答格式：[主體, 關係, 客體] 的列表，如果沒有則返回空列表 []"
            )

            sample[self.output_key] = instruction
            logging.debug(f"生成指令成功，长度：{len(instruction)} 字符")

        except Exception as e:
            logging.error(f"get_instruction 生成出错：{e}")
            sample[self.output_key] = "生成指令失敗"

        return sample
