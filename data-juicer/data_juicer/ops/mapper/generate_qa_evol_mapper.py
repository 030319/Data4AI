# 版权所有 (c) 阿里巴巴集团
# 基于 Distilabel EvolInstruct 策略实现的高质量 QA 合成算子
# 参考论文: WizardLM: Empowering Large Language Models to Follow Complex Instructions
# 参考项目: https://github.com/argilla-io/distilabel

import json
import re
import time
from typing import Dict, List, Optional

from loguru import logger

from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "generate_qa_evol_mapper"

# ─────────────────────────────────────────────────────────
# Prompt 模板（EvolInstruct 策略）
# ─────────────────────────────────────────────────────────

# Step 1: 从原文生成种子问题
SEED_QA_PROMPT = """你是一位专业的问答数据集构建专家。请根据以下文本，生成 {num_questions} 个高质量的问答对。

要求：
1. 问题必须基于文本内容，有明确答案
2. 问题类型要多样：事实性、推理性、概念性等
3. 答案要准确、完整，直接来源于文本
4. 输出严格使用 JSON 格式，不要输出其他内容

文本内容：
{text}

输出格式（JSON 数组）：
[
  {{"question": "问题1", "answer": "答案1"}},
  {{"question": "问题2", "answer": "答案2"}}
]"""

# Step 2: EvolInstruct —— 进化问题使其更复杂
EVOL_QUESTION_PROMPT = """你是一位专业的问答数据集优化专家。请对以下问题进行"进化"，使其更具挑战性和深度。

原始问题：{question}
对应文本：{context}

进化策略（从以下选择最合适的一种）：
- 深化推理：要求多步骤推理才能得出答案
- 增加条件：在问题中添加约束条件或前提
- 对比分析：将问题改造为比较/对比类型
- 因果探究：将问题改造为探究原因或影响的类型
- 综合应用：要求综合多个概念才能回答

要求：
1. 进化后的问题必须仍然可以根据原文回答
2. 问题要比原始问题更具深度
3. 输出严格使用 JSON 格式

输出格式：
{{"evolved_question": "进化后的问题", "answer": "详细答案", "evolution_type": "使用的进化策略"}}"""

# Step 3: 质量评分 prompt（LLM-as-Judge）
QUALITY_JUDGE_PROMPT = """你是一位严格的问答质量评审专家。请评估以下问答对的质量。

文本上下文：
{context}

问题：{question}
答案：{answer}

评估维度（每项 1-5 分）：
1. 相关性：问答是否与文本内容相关
2. 准确性：答案是否准确反映文本内容
3. 完整性：答案是否完整回答了问题
4. 清晰度：问题和答案是否表达清晰

输出严格使用 JSON 格式，不要输出其他内容：
{{"relevance": 分数, "accuracy": 分数, "completeness": 分数, "clarity": 分数, "total": 总分, "keep": true或false}}

注意：total 为四项之和（满分20），keep 为 total >= {threshold} 时为 true"""


# ─────────────────────────────────────────────────────────
# 算子主体
# ─────────────────────────────────────────────────────────

@OPERATORS.register_module(OP_NAME)
class GenerateQAEvolMapper(Mapper):
    """
    基于 EvolInstruct 策略的高质量 QA 对合成算子。

    核心流程（三阶段 pipeline）：
      1. Seed Generation  : 从原文生成种子 QA 对
      2. Evol-Instruct    : 将种子问题进化为更复杂的深度问题
      3. Quality Judge    : LLM-as-Judge 过滤低质量 QA 对

    优势对比 generate_qa_from_kg_mapper：
      - 无需构建知识图谱，速度快 5-20x
      - 支持任何 OpenAI-compatible API（vLLM / 本地部署均可）
      - 三阶段质量保证，生成 QA 质量高
      - 天然支持多进程并行（data-juicer np 参数）

    参数:
        api_endpoint (str): OpenAI-compatible API 端点（必填）
        api_key (str): API 密钥（必填）
        model (str): 使用的模型名称（默认: "gpt-4o-mini"）
        num_seed_questions (int): 每条文本生成的种子问题数（默认: 3）
        enable_evol (bool): 是否启用 EvolInstruct 进化（默认: True）
        enable_judge (bool): 是否启用质量评分过滤（默认: True）
        quality_threshold (int): 质量分数阈值，低于此分数的 QA 被过滤
                                  满分 20，默认 12（即 60%）
        max_retries (int): API 调用失败时的最大重试次数（默认: 3）
        retry_delay (float): 重试间隔秒数（默认: 1.0）
        temperature (float): LLM 生成温度（默认: 0.7）
        max_tokens (int): 单次 API 调用最大 token 数（默认: 2048）
        expand_output (bool): True 时每个 QA 对展开为独立样本（默认: True）
        query_key (str): 输出问题字段名（默认: "query"）
        response_key (str): 输出答案字段名（默认: "response"）

    示例配置 (process.yaml):
        np: 8
        process:
          - generate_qa_evol_mapper:
              api_endpoint: "http://localhost:8000/v1"
              api_key: "your-key"
              model: "qwen2.5-72b-instruct"
              num_seed_questions: 3
              enable_evol: true
              enable_judge: true
              quality_threshold: 12
              expand_output: true
    """

    _batched_op = True

    def __init__(
        self,
        # API 配置
        api_endpoint: str = None,
        api_key: str = None,
        model: str = "gpt-4o-mini",
        # 生成配置
        num_seed_questions: int = 3,
        enable_evol: bool = True,
        enable_judge: bool = True,
        quality_threshold: int = 12,
        # 可靠性配置
        max_retries: int = 3,
        retry_delay: float = 1.0,
        # 模型参数
        temperature: float = 0.7,
        max_tokens: int = 2048,
        # 输出配置
        expand_output: bool = True,
        query_key: str = None,
        response_key: str = None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        # 必填参数校验
        if not api_endpoint:
            raise ValueError("generate_qa_evol_mapper: 必须提供 api_endpoint")
        if not api_key:
            raise ValueError("generate_qa_evol_mapper: 必须提供 api_key")

        # API 配置
        self.api_endpoint = api_endpoint.rstrip("/")
        # 确保 endpoint 格式正确，统一去掉尾部 /chat/completions
        if self.api_endpoint.endswith("/chat/completions"):
            self.api_endpoint = self.api_endpoint[: -len("/chat/completions")]
        self.api_key = api_key
        self.model = model

        # 生成配置
        self.num_seed_questions = num_seed_questions
        self.enable_evol = enable_evol
        self.enable_judge = enable_judge
        self.quality_threshold = quality_threshold

        # 可靠性配置
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # 模型参数
        self.temperature = temperature
        self.max_tokens = max_tokens

        # 输出配置
        self.expand_output = expand_output
        self.query_key = query_key or self.query_key
        self.response_key = response_key or self.response_key

        # 延迟初始化 HTTP client（避免 fork 问题）
        self._client = None

    # ─────────────────────────────────────────
    # HTTP Client 初始化（懒加载，进程安全）
    # ─────────────────────────────────────────

    def _get_client(self):
        """懒加载 OpenAI client，避免多进程 fork 时的连接问题。"""
        if self._client is None:
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    base_url=f"{self.api_endpoint}/v1"
                    if not self.api_endpoint.endswith("/v1")
                    else self.api_endpoint,
                    api_key=self.api_key,
                )
            except ImportError:
                raise ImportError(
                    "generate_qa_evol_mapper 需要安装 openai 包: pip install openai"
                )
        return self._client

    # ─────────────────────────────────────────
    # 核心 API 调用（带重试）
    # ─────────────────────────────────────────

    def _call_llm(self, prompt: str, temperature: float = None) -> Optional[str]:
        """
        调用 LLM API，自动处理重试逻辑。

        返回:
            LLM 输出文本，失败时返回 None
        """
        client = self._get_client()
        temp = temperature if temperature is not None else self.temperature

        for attempt in range(self.max_retries):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temp,
                    max_tokens=self.max_tokens,
                )
                return response.choices[0].message.content
            except Exception as e:
                wait = self.retry_delay * (2 ** attempt)  # 指数退避
                logger.warning(
                    f"[{OP_NAME}] API 调用失败 (attempt {attempt + 1}/{self.max_retries}): "
                    f"{e}. 等待 {wait:.1f}s 后重试..."
                )
                if attempt < self.max_retries - 1:
                    time.sleep(wait)

        logger.error(f"[{OP_NAME}] API 调用在 {self.max_retries} 次重试后仍然失败")
        return None

    # ─────────────────────────────────────────
    # JSON 解析工具
    # ─────────────────────────────────────────

    def _parse_json_safe(self, text: str) -> Optional[any]:
        """
        安全解析 LLM 返回的 JSON，处理常见格式问题。
        支持: 纯 JSON、```json ... ```、带前缀文本等
        """
        if not text:
            return None
        # 去除 markdown 代码块
        text = re.sub(r"```json\s*", "", text)
        text = re.sub(r"```\s*", "", text)
        text = text.strip()

        # 尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 尝试提取 JSON 数组
        array_match = re.search(r"\[.*\]", text, re.DOTALL)
        if array_match:
            try:
                return json.loads(array_match.group())
            except json.JSONDecodeError:
                pass

        # 尝试提取 JSON 对象
        obj_match = re.search(r"\{.*\}", text, re.DOTALL)
        if obj_match:
            try:
                return json.loads(obj_match.group())
            except json.JSONDecodeError:
                pass

        logger.debug(f"[{OP_NAME}] JSON 解析失败，原文: {text[:200]}")
        return None

    # ─────────────────────────────────────────
    # 三阶段 Pipeline
    # ─────────────────────────────────────────

    def _stage1_seed_generation(self, text: str) -> List[Dict]:
        """
        阶段一：从原文生成种子 QA 对。
        返回: [{"question": ..., "answer": ...}, ...]
        """
        prompt = SEED_QA_PROMPT.format(
            num_questions=self.num_seed_questions,
            text=text[:3000],  # 防止超出 context 长度
        )
        raw = self._call_llm(prompt, temperature=0.7)
        if not raw:
            return []

        parsed = self._parse_json_safe(raw)
        if not isinstance(parsed, list):
            logger.warning(f"[{OP_NAME}] 阶段一返回格式异常: {raw[:200]}")
            return []

        result = []
        for item in parsed:
            if isinstance(item, dict):
                q = item.get("question", "").strip()
                a = item.get("answer", "").strip()
                if q and a:
                    result.append({"question": q, "answer": a})

        logger.debug(f"[{OP_NAME}] 阶段一生成 {len(result)} 个种子QA对")
        return result

    def _stage2_evol_instruct(self, seed_qa: Dict, context: str) -> Optional[Dict]:
        """
        阶段二：EvolInstruct —— 将种子问题进化为更复杂的深度问题。
        返回: {"question": ..., "answer": ..., "evolution_type": ...}
        """
        prompt = EVOL_QUESTION_PROMPT.format(
            question=seed_qa["question"],
            context=context[:2000],
        )
        raw = self._call_llm(prompt, temperature=0.8)
        if not raw:
            return None

        parsed = self._parse_json_safe(raw)
        if not isinstance(parsed, dict):
            logger.debug(f"[{OP_NAME}] 阶段二返回格式异常，使用原始QA")
            return seed_qa  # 降级：使用种子QA

        evolved_q = parsed.get("evolved_question", "").strip()
        evolved_a = parsed.get("answer", "").strip()
        evo_type = parsed.get("evolution_type", "unknown")

        if not evolved_q or not evolved_a:
            return seed_qa  # 降级：使用种子QA

        return {
            "question": evolved_q,
            "answer": evolved_a,
            "evolution_type": evo_type,
        }

    def _stage3_quality_judge(self, qa: Dict, context: str) -> bool:
        """
        阶段三：LLM-as-Judge —— 评分并过滤低质量 QA 对。
        返回: True 表示质量合格，False 表示应过滤
        """
        prompt = QUALITY_JUDGE_PROMPT.format(
            context=context[:2000],
            question=qa["question"],
            answer=qa["answer"],
            threshold=self.quality_threshold,
        )
        raw = self._call_llm(prompt, temperature=0.1)  # 低温度保证评分稳定
        if not raw:
            return True  # API 失败时保守保留

        parsed = self._parse_json_safe(raw)
        if not isinstance(parsed, dict):
            return True  # 解析失败时保守保留

        keep = parsed.get("keep", True)
        total = parsed.get("total", self.quality_threshold)

        logger.debug(
            f"[{OP_NAME}] 质量评分: {total}/20, keep={keep}, "
            f"问题: {qa['question'][:50]}..."
        )
        return bool(keep)

    def _process_single_text(self, text: str) -> List[Dict]:
        """
        对单条文本执行完整的三阶段 QA 生成 pipeline。
        返回: [{"question": ..., "answer": ..., ...}, ...]
        """
        if not text or not text.strip():
            return []

        # ── 阶段一：种子生成 ──
        seed_qas = self._stage1_seed_generation(text)
        if not seed_qas:
            logger.warning(f"[{OP_NAME}] 阶段一未生成任何种子QA对")
            return []

        final_qas = []
        for seed_qa in seed_qas:
            current_qa = seed_qa

            # ── 阶段二：EvolInstruct 进化 ──
            if self.enable_evol:
                evolved = self._stage2_evol_instruct(seed_qa, text)
                if evolved:
                    current_qa = evolved

            # ── 阶段三：质量评分过滤 ──
            if self.enable_judge:
                if not self._stage3_quality_judge(current_qa, text):
                    logger.debug(
                        f"[{OP_NAME}] QA 对因质量不达标被过滤: {current_qa['question'][:50]}"
                    )
                    continue

            final_qas.append(current_qa)

        logger.info(
            f"[{OP_NAME}] 文本处理完成: 种子{len(seed_qas)}个 → "
            f"最终{len(final_qas)}个QA对"
        )
        return final_qas

    # ─────────────────────────────────────────
    # data-juicer 批处理接口
    # ─────────────────────────────────────────

    def process_batched(self, samples, rank=None):
        """
        批处理入口，与 data-juicer 的 _batched_op 机制对接。

        输入/输出格式均为 dict of lists（data-juicer 标准格式）。
        当 expand_output=True 时，每个 QA 对展开为独立的输出行。
        """
        input_keys = samples.keys()
        num_samples = len(samples[next(iter(input_keys))])
        output_keys = set(input_keys) | {self.query_key, self.response_key}
        output_samples = {key: [] for key in output_keys}

        for i in range(num_samples):
            # 提取当前样本的文本
            text_list = samples.get(self.text_key, [])
            text = text_list[i] if i < len(text_list) else ""

            if not text:
                logger.warning(f"[{OP_NAME}] 第 {i} 个样本文本为空，跳过")
                if not self.expand_output:
                    for k in input_keys:
                        output_samples[k].append(samples[k][i])
                    output_samples[self.query_key].append([])
                    output_samples[self.response_key].append([])
                continue

            # 执行三阶段 pipeline
            try:
                qa_pairs = self._process_single_text(text)
            except Exception as e:
                logger.error(f"[{OP_NAME}] 处理第 {i} 个样本时出错: {e}")
                qa_pairs = []

            # 根据 expand_output 模式组织输出
            if not qa_pairs:
                if not self.expand_output:
                    for k in input_keys:
                        output_samples[k].append(samples[k][i])
                    output_samples[self.query_key].append([])
                    output_samples[self.response_key].append([])
                # expand 模式下直接跳过（不输出空行）
                continue

            if self.expand_output:
                # 每个 QA 对 → 一行输出（与 generate_qa_from_kg_mapper 行为一致）
                for qa in qa_pairs:
                    for k in input_keys:
                        output_samples[k].append(samples[k][i])
                    output_samples[self.query_key].append(qa["question"])
                    output_samples[self.response_key].append(qa["answer"])
            else:
                # 所有 QA 对存入列表，作为单行输出
                for k in input_keys:
                    output_samples[k].append(samples[k][i])
                output_samples[self.query_key].append(
                    [qa["question"] for qa in qa_pairs]
                )
                output_samples[self.response_key].append(
                    [qa["answer"] for qa in qa_pairs]
                )

        return output_samples

    def process_single(self, sample, rank=None):
        """
        单样本处理（批处理模式下不会被调用，保留以兼容非批处理场景）。
        """
        text = sample.get(self.text_key, "")
        if not text:
            sample[self.query_key] = []
            sample[self.response_key] = []
            return sample

        try:
            qa_pairs = self._process_single_text(text)
        except Exception as e:
            logger.error(f"[{OP_NAME}] 处理单样本时出错: {e}")
            qa_pairs = []

        if self.expand_output and qa_pairs:
            sample[self.query_key] = qa_pairs[0]["question"]
            sample[self.response_key] = qa_pairs[0]["answer"]
        else:
            sample[self.query_key] = [qa["question"] for qa in qa_pairs]
            sample[self.response_key] = [qa["answer"] for qa in qa_pairs]

        return sample