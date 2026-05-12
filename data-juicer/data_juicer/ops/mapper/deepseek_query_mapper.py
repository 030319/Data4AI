import logging
import os
import time

from openai import OpenAI

from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "deepseek_query_mapper"


@OPERATORS.register_module(OP_NAME)
class DeepSeekQueryMapper(Mapper):
    def __init__(
        self,
        text_key: str = "text",
        output_key: str = "deepseek_answer",
        model: str = "deepseek-chat",
        system_prompt: str = "你是一个专业的金融分析师。",
        api_key: str = None,
        base_url: str = "https://api.deepseek.com",
        max_retry: int = 3,
        sleep_time: float = 1.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.text_key = text_key
        self.output_key = output_key
        self.model = model
        self.system_prompt = system_prompt
        self.max_retry = max_retry
        self.sleep_time = sleep_time
        self.base_url = base_url

        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")

        if self.api_key is None:
            raise ValueError("DeepSeek API key not provided.")

        # ❗ 不在这里创建 client
        self.client = None

        logging.info("DeepSeekQueryMapper initialized")

    def _get_client(self):
        """懒加载 client，避免 pickle 问题"""
        if self.client is None:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self.client

    def process_single(self, sample: dict) -> dict:

        prompt = sample.get(self.text_key, "")

        if not prompt:
            sample[self.output_key] = ""
            return sample

        client = self._get_client()

        retry = 0
        answer = ""

        while retry < self.max_retry:
            try:
                completion = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.7,
                )

                answer = completion.choices[0].message.content
                break

            except Exception as e:
                retry += 1
                logging.warning(f"Retry {retry} for DeepSeek call. Error: {e}")
                time.sleep(self.sleep_time)

        sample[self.output_key] = answer
        return sample
