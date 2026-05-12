# data_juicer/ops/mapper/gpt4_to_llama.py

from data_juicer.ops.base_op import OPERATORS, Mapper
from typing import Dict, Any, List
import logging

OP_NAME = "gpt4_to_llama_mapper"


@OPERATORS.register_module(OP_NAME)
class Gpt4ToLlamaMapper(Mapper):
    """将 GPT-4 生成的 prompt-response 数据转换为 LLaMA 训练格式（conversations）。"""

    def __init__(
        self,
        prompt_key: str = "prompt",  # 输入 prompt 字段
        response_key: str = "response",  # 输入 response 字段
        symbol_key: str = "symbol",  # 可选股票代码字段
        output_key: str = "conversations",  # 输出 conversations 字段
        with_basics: bool = True,  # 是否添加基础系统提示
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.prompt_key = prompt_key
        self.response_key = response_key
        self.symbol_key = symbol_key
        self.output_key = output_key
        self.with_basics = with_basics
        logging.info(
            f"Gpt4ToLlamaMapper initialized: "
            f"prompt_key={prompt_key}, response_key={response_key}, "
            f"symbol_key={symbol_key}, output_key={output_key}, with_basics={with_basics}"
        )

    def process_single(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        对单笔样本进行 GPT-4 到 LLaMA 格式转换。
        生成 system + user + assistant 的 conversations 列表。
        """
        prompt = sample.get(self.prompt_key, "")
        response = sample.get(self.response_key, "")
        symbol = sample.get(self.symbol_key, "")

        if not prompt or not response:
            logging.debug("Missing prompt or response, set empty conversations")
            sample[self.output_key] = []
            return sample

        try:
            conversations: List[Dict[str, str]] = []

            # 可选系统提示（with_basics=True 时添加）
            if self.with_basics:
                system_content = "你是一位专业的金融分析师，专注于股票市场、财务报表和投资策略。请用专业、客观、准确的语言回答问题。"
                if symbol:
                    system_content += f" 股票代码：{symbol}"
                conversations.append({"role": "system", "content": system_content})

            # user prompt
            conversations.append({"role": "user", "content": prompt})

            # assistant response
            conversations.append({"role": "assistant", "content": response})

            sample[self.output_key] = conversations
            logging.debug(f"Converted to conversations: {len(conversations)} roles")

        except Exception as e:
            logging.error(f"Error in gpt4_to_llama: {e}, set empty")
            sample[self.output_key] = []

        return sample
