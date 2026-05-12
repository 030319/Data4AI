import re
import requests
from typing import Dict, Tuple, List
from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "generate_qa_with_thinking_mapper"


@OPERATORS.register_module(OP_NAME)
class GenerateQAWithThinkingMapper(Mapper):
    _batched_op = True

    def __init__(
        self,
        api_url: str = "",
        api_key: str = "",
        model_name: str = "Qwen3-4B",
        max_chunk_length: int = 2000,
        min_thinking_length: int = 5,  # 放宽
        min_answer_length: int = 1,  # 放宽
        min_question_length: int = 5,
        target_qa_count: int = 6,  # 目标设为 6
        text_key: str = "text",
        query_key: str = "query",
        response_key: str = "response",
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.api_url = api_url
        self.api_key = api_key
        self.model_name = model_name
        self.max_chunk_length = max_chunk_length
        self.min_thinking_length = min_thinking_length
        self.min_answer_length = min_answer_length
        self.min_question_length = min_question_length
        self.target_qa_count = target_qa_count
        self.text_key = text_key
        self.query_key = query_key
        self.response_key = response_key

    def _call_api(self, prompt: str) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.85,
        }
        try:
            resp = requests.post(
                self.api_url, json=payload, headers=headers, timeout=120
            )
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception:
            return ""

    def _clean_generated_text(self, text: str) -> str:
        if not text:
            return ""

        cleaned = text.replace("**", "").replace("###", "").strip()
        cleaned = re.sub(
            r"(?i)^we have a user request:.*$", "", cleaned, flags=re.MULTILINE
        )
        cleaned = re.sub(r"(?i)^the user gave .*$", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"(?i)^response[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"(?i)^answer[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"(?i)^analysis[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"(?i)^reasoning[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(
            r"(?i)^1\.\s*analysis[:：]?\s*", "", cleaned, flags=re.MULTILINE
        )
        cleaned = re.sub(
            r"(?i)^2\.\s*reasoning[:：]?\s*", "", cleaned, flags=re.MULTILINE
        )
        cleaned = re.sub(
            r"(?i)^3\.\s*conclusion[:：]?\s*", "", cleaned, flags=re.MULTILINE
        )
        cleaned = re.sub(r"(?i)^结论[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"(?i)^分析[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"(?i)^推理[:：]\s*", "", cleaned, flags=re.MULTILINE)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned.strip(" \n：:*-")

    def _purify_query(self, raw_query: str) -> str:
        """极致清洗：只留问句"""
        q = raw_query.strip()
        # 截断锚点
        anchors = [r"#\s*问题", r"\*\*\s*问题\s*\*\*[:：]?", r"问题[:：]", r"提问[:：]"]
        for anchor in anchors:
            parts = re.split(anchor, q, flags=re.IGNORECASE)
            if len(parts) > 1:
                q = parts[-1].strip()
                break
        # 移除前缀
        q = re.sub(
            r"^(问题|提问|生成的问题|我的提问|提问如下|因此问题是|请问)[:：\s]*", "", q
        ).strip()
        # 取最后一行带问号的
        lines = [l.strip() for l in q.split("\n") if l.strip()]
        for line in reversed(lines):
            if "?" in line or "？" in line:
                return self._clean_generated_text(line)
        return self._clean_generated_text(lines[-1] if lines else "")

    def _parse_thinking_and_answer(self, response: str) -> Tuple[str, str]:
        if not response:
            return "", ""
        content = re.sub(r"</?think>", "", response, flags=re.IGNORECASE).strip()
        thinking, answer = "", ""
        # 寻找结论点
        if "结论" in content:
            parts = re.split(r"(?:3\.|结论)[:：\s]*", content)
            if len(parts) > 1:
                answer, thinking = parts[-1].strip(), parts[0].strip()
        elif re.search(r"\d+\.", content):
            parts = re.split(r"\d+\.", content)
            answer, thinking = (
                parts[-1].strip(),
                "\n".join([p.strip() for p in parts[1:-1] if p.strip()]),
            )
        else:
            sentences = re.split(r"[。！？\n]", content)
            answer = sentences[-1].strip() if sentences else content
            thinking = content.replace(answer, "").strip() or "逻辑推导"
        return self._clean_generated_text(thinking), self._clean_generated_text(answer)

    def _format_three_sections(self, thinking: str, answer: str) -> str:
        """Format response as rationale-first training text.

        Keep the runnable v10 flat-map behavior unchanged and only change the
        response text shape to explicit sections that are easier for training:
        依据 -> 判断过程 -> 结论.
        """
        basis = thinking or "逻辑推导"
        reasoning = thinking or "根据上下文信息进行判断，得到如下结论。"
        return f"依据：\n{basis}\n\n判断过程：\n{reasoning}\n\n结论：\n{answer}"

    def _build_qa_pairs(self, text: str) -> List[Tuple[str, str]]:
        if not text:
            return []

        chunk = text[: self.max_chunk_length]
        chunk_queries, chunk_answers = [], []
        qa_pairs: List[Tuple[str, str]] = []

        for _ in range(self.target_qa_count * 2):
            if len(chunk_queries) >= self.target_qa_count:
                break

            history = (
                f"【避开已知结论】：{', '.join(chunk_answers[-3:])}"
                if chunk_answers
                else ""
            )
            t_prompt = (
                f"上下文：{chunk}\n{history}\n"
                f"要求：请基于上下文先给出可核查的依据，再给出判断过程，最后给出结论。"
                f"输出格式必须严格为：1.依据 2.判断过程 3.结论。"
                f"其中“依据”必须引用或概括原文中的关键信息点，“判断过程”必须说明如何从依据推到结论，"
                f"禁止只重复问题后直接回答。严禁废话。"
            )

            t_resp = self._call_api(t_prompt)
            thinking, answer = self._parse_thinking_and_answer(t_resp)

            if (
                not answer
                or len(answer) < self.min_answer_length
                or answer in chunk_answers
            ):
                continue

            q_prompt = (
                f"针对答案“{answer}”倒推一个问题。要求：【直接输出问题内容】，"
                f"绝对禁止包含任何分析过程或引导语。上下文参考：{chunk[:200]}..."
            )
            q_raw = self._call_api(q_prompt)
            clean_q = self._purify_query(q_raw)

            if (
                clean_q
                and len(clean_q) > self.min_question_length
                and clean_q not in chunk_queries
            ):
                chunk_queries.append(clean_q)
                chunk_answers.append(answer)
                response = self._format_three_sections(thinking, answer)
                qa_pairs.append((clean_q, response))

        return qa_pairs

    def process_batched(self, samples, rank=None):
        input_keys = samples.keys()
        num_samples = len(samples[next(iter(input_keys))])
        output_keys = input_keys | {self.query_key, self.response_key}
        output_samples = {key: [] for key in output_keys}

        for i in range(num_samples):
            text = samples[self.text_key][i]
            qa_pairs = self._build_qa_pairs(text)

            for query, response in qa_pairs:
                for input_k in input_keys:
                    output_samples[input_k].append(samples[input_k][i])
                output_samples[self.query_key].append(query)
                output_samples[self.response_key].append(response)

        return output_samples

    def process_single(self, sample: Dict) -> Dict:
        qa_pairs = self._build_qa_pairs(sample.get(self.text_key, ""))
        sample[self.query_key], sample[self.response_key] = "", ""
        if qa_pairs:
            sample[self.query_key], sample[self.response_key] = qa_pairs[0]
        return sample
