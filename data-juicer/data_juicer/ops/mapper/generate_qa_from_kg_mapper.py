# 版权所有 (c) 阿里巴巴集团

import json
import os
import time

from data_juicer.ops.base_op import OPERATORS, Mapper
from loguru import logger

OP_NAME = "generate_qa_from_kg_mapper"

# 固定常量，基于debug.py的默认值
DEFAULT_TOKENIZER = "cl100k_base"
DEFAULT_CHUNK_SIZE = 1024
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_BIDIRECTIONAL = False
DEFAULT_ISOLATED_NODE_STRATEGY = "ignore"
DEFAULT_LOSS_STRATEGY = "only_edge"
DEFAULT_SEARCH_TYPES = ["google"]
DEFAULT_QUIZ_SAMPLES = 2

# 遍历策略默认值（可通过kwargs覆盖）
DEFAULT_MAX_DEPTH = 5
DEFAULT_MAX_EXTRA_EDGES = 20
DEFAULT_MAX_TOKENS = 256
DEFAULT_EXPAND_METHOD = "max_width"
DEFAULT_EDGE_SAMPLING = "random"


@OPERATORS.register_module(OP_NAME)
class GenerateQAFromKGMapper(Mapper):
    # 启用批处理模式以支持一个输入样本生成多个输出样本
    _batched_op = True

    """
    使用知识图谱从输入文本生成问答对。

    此操作符使用GraphGen库从输入文本构建知识图谱，然后遍历图谱生成QA对。

    参数:
        text_key: 输入文本字段名（默认："text"）
        query_key: 问题输出字段名（默认："query"）
        response_key: 答案输出字段名（默认："response"）
        graphgen_mode: QA生成类型 - "atomic", "aggregated", "multi_hop"或"cot"（默认："aggregated"）
        working_dir: GraphGen的工作目录（默认：使用操作符的工作目录）
        expand_output: 如果为False，返回1个样本和QA列表；如果为True，展开为N个样本（默认：False）
        max_depth: 最大图遍历深度（默认：5）
        max_extra_edges: 最大额外边数（默认：20）
        max_tokens: 答案中的最大token数（默认：256）
        expand_method: 图扩展方法 - "max_width"或"max_tokens"（默认："max_width"）
        edge_sampling: 边采样策略 - "random", "max_loss"或"min_loss"（默认："random"）
        search_enabled: 启用网络搜索（默认：False）
        quiz_enabled: 启用测验生成（默认：False）
        synth_model: 环境设置的合成器模型名（默认：None）
        synth_endpoint: 环境设置的合成器API端点（默认：None）
        synth_api_key: 环境设置的合成器API密钥（默认：None）
        judge_model: 环境设置的评判模型名（默认：None）
        judge_endpoint: 环境设置的评判API端点（默认：None）
        judge_api_key: 环境设置的评判API密钥（默认：None）
        **kwargs: 其他遍历策略参数（例如chunk_size, chunk_overlap等）
    """

    def __init__(
        self,
        # Field keys
        text_key: str = None,
        query_key: str = None,
        response_key: str = None,
        # GraphGen configuration
        graphgen_mode: str = "aggregated",
        working_dir: str = None,
        # Output mode
        expand_output: bool = False,
        # Common traverse strategy parameters (exposed for user override)
        max_depth: int = DEFAULT_MAX_DEPTH,
        max_extra_edges: int = DEFAULT_MAX_EXTRA_EDGES,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        expand_method: str = DEFAULT_EXPAND_METHOD,
        edge_sampling: str = DEFAULT_EDGE_SAMPLING,
        # Optional features
        search_enabled: bool = False,
        quiz_enabled: bool = False,
        # Model configuration (for environment setup)
        synth_model: str = None,
        synth_endpoint: str = None,
        synth_api_key: str = None,
        judge_model: str = None,
        judge_endpoint: str = None,
        judge_api_key: str = None,
        # Additional kwargs for advanced configuration
        **kwargs,
    ):
        super().__init__(**kwargs)

        # Set field keys
        self.text_key = text_key or self.text_key
        self.query_key = query_key or self.query_key
        self.response_key = response_key or self.response_key

        # GraphGen configuration
        self.graphgen_mode = graphgen_mode
        self.expand_output = expand_output

        # Split configuration (use defaults or override via kwargs)
        self.chunk_size = kwargs.pop("chunk_size", DEFAULT_CHUNK_SIZE)
        self.chunk_overlap = kwargs.pop("chunk_overlap", DEFAULT_CHUNK_OVERLAP)
        self.tokenizer = kwargs.pop("tokenizer", DEFAULT_TOKENIZER)

        # Traverse strategy (exposed parameters)
        self.bidirectional = kwargs.pop("bidirectional", DEFAULT_BIDIRECTIONAL)
        self.edge_sampling = edge_sampling
        self.expand_method = expand_method
        self.isolated_node_strategy = kwargs.pop(
            "isolated_node_strategy", DEFAULT_ISOLATED_NODE_STRATEGY
        )
        self.max_depth = max_depth
        self.max_extra_edges = max_extra_edges
        self.max_tokens = max_tokens
        self.loss_strategy = kwargs.pop("loss_strategy", DEFAULT_LOSS_STRATEGY)

        # Search configuration
        self.search_enabled = search_enabled
        self.search_types = kwargs.pop("search_types", DEFAULT_SEARCH_TYPES[:])

        # Quiz and judge strategy
        self.quiz_enabled = quiz_enabled
        self.quiz_samples = kwargs.pop("quiz_samples", DEFAULT_QUIZ_SAMPLES)
        self.re_judge = kwargs.pop("re_judge", False)

        # Set working directory
        if working_dir is None:
            working_dir = self.work_dir

        # Ensure working_dir is not None and is a valid path
        if working_dir is None:
            # Fallback to a default cache directory
            import tempfile

            working_dir = os.path.join(tempfile.gettempdir(), "graphgen_cache")

        self.working_dir = working_dir

        # Store model configuration for environment setup
        self.synth_model = synth_model
        self.synth_endpoint = synth_endpoint
        self.synth_api_key = synth_api_key
        self.judge_model = judge_model
        self.judge_endpoint = judge_endpoint
        self.judge_api_key = judge_api_key

    def _setup_environment(self):
        """根据模型配置设置GraphGen的环境变量。"""
        # 合成器（用于图构建和QA生成）
        if self.synth_model:
            os.environ["SYNTHESIZER_MODEL"] = self.synth_model
        if self.synth_endpoint:
            # 确保 base_url 格式正确，OpenAI 客户端会自动添加 /chat/completions 路径
            base_url = self.synth_endpoint.rstrip("/")
            if base_url.endswith("/chat/completions"):
                base_url = base_url[: -len("/chat/completions")]
            os.environ["SYNTHESIZER_BASE_URL"] = base_url
        if self.synth_api_key:
            os.environ["SYNTHESIZER_API_KEY"] = self.synth_api_key

        # 训练生（用于测验判断）
        if self.judge_model:
            os.environ["TRAINEE_MODEL"] = self.judge_model
        if self.judge_endpoint:
            # 确保 base_url 格式正确，OpenAI 客户端会自动添加 /chat/completions 路径
            base_url = self.judge_endpoint.rstrip("/")
            if base_url.endswith("/chat/completions"):
                base_url = base_url[: -len("/chat/completions")]
            os.environ["TRAINEE_BASE_URL"] = base_url
        if self.judge_api_key:
            os.environ["TRAINEE_API_KEY"] = self.judge_api_key

    def _create_temp_input(self, text: str) -> tuple:
        """为GraphGen创建临时JSONL输入文件。"""
        # 使用时间戳 + 随机数创建更唯一的ID，避免多进程冲突
        import random

        unique_id = int(time.time() * 1000000) + random.randint(0, 999999)
        input_file = os.path.join(self.working_dir, f"input_{unique_id}.jsonl")

        # 确保工作目录存在
        os.makedirs(self.working_dir, exist_ok=True)

        # 写入JSONL文件（GraphGen期望"content"字段）
        with open(input_file, "w", encoding="utf-8") as f:
            json.dump({"content": text}, f, ensure_ascii=False)
            f.write("\n")

        return input_file, unique_id

    def _build_graphgen_config(self, input_file: str, unique_id: int) -> dict:
        """构建GraphGen配置字典。"""
        return {
            "read": {"input_file": input_file},
            "split": {
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
            },
            "output_data_type": self.graphgen_mode,
            "output_data_format": "ChatML",  # 固定为ChatML格式
            "tokenizer": self.tokenizer,
            "search": {
                "enabled": self.search_enabled,
                "search_types": self.search_types,
            },
            "quiz_and_judge_strategy": {
                "enabled": self.quiz_enabled,
                "quiz_samples": self.quiz_samples,
                "re_judge": self.re_judge,
            },
            "traverse_strategy": {
                "bidirectional": self.bidirectional,
                "edge_sampling": self.edge_sampling,
                "expand_method": self.expand_method,
                "isolated_node_strategy": self.isolated_node_strategy,
                "max_depth": self.max_depth,
                "max_extra_edges": self.max_extra_edges,
                "max_tokens": self.max_tokens,
                "loss_strategy": self.loss_strategy,
            },
            # GraphGen兼容性的内部字段
            "input_file": input_file,
            "input_data_type": "raw",
        }

    def _process_with_graphgen(self, text: str) -> list[dict]:
        """使用GraphGen库处理文本以生成QA对。"""
        # 从本地graphgen模块导入
        import os
        import sys

        # 临时将映射器目录添加到sys.path以便导入graphgen
        mapper_dir = os.path.dirname(__file__)
        if mapper_dir not in sys.path:
            sys.path.insert(0, mapper_dir)

        try:
            # 现在可以从映射器目录导入graphgen作为模块
            from graphgen.graphgen import GraphGen
        finally:
            # 清理sys.path
            if mapper_dir in sys.path:
                sys.path.remove(mapper_dir)

        # 设置环境变量
        self._setup_environment()

        # 为当前样本创建唯一的临时输入文件和工作目录
        unique_id = int(time.time() * 1000000) % 1000000  # 使用微妙部分创建唯一ID
        temp_working_dir = os.path.join(self.working_dir, f"temp_{unique_id}")
        os.makedirs(temp_working_dir, exist_ok=True)

        try:
            # 创建临时输入文件
            input_file, _ = self._create_temp_input(text)

            # 使用当前样本的唯一工作目录
            temp_input_file = os.path.join(
                temp_working_dir, os.path.basename(input_file)
            )
            # 移动文件到临时目录
            import shutil

            shutil.move(input_file, temp_input_file)

            # 构建配置，使用临时工作目录
            config = self._build_graphgen_config(temp_input_file, unique_id)

            # 初始化GraphGen，使用临时工作目录
            graph_gen = GraphGen(
                working_dir=temp_working_dir, unique_id=unique_id, config=config
            )

            # 构建知识图谱
            graph_gen.insert()

            # 可选：测验和判断
            if config["quiz_and_judge_strategy"]["enabled"]:
                graph_gen.quiz()
                graph_gen.judge()

            # 通过遍历图谱生成QA对
            graph_gen.traverse()

            # 获取结果
            qa_results = graph_gen.qa_storage.data

            if not qa_results:
                logger.warning("GraphGen遍历返回空结果。qa_storage.data为空。")

            return qa_results if qa_results else []

        finally:
            # 清理临时工作目录
            try:
                import shutil

                shutil.rmtree(temp_working_dir)
            except Exception:
                pass

    def process_batched(self, samples, rank=None):
        """
        批处理方法，支持一个输入样本生成多个输出样本。

        对于每个输入文本：
        1. 调用 GraphGen 生成多个 QA 对
        2. 将每个 QA 对展开为独立的输出样本（当 expand_output=True）
        3. 保持其他字段与原始样本一致

        参数:
            samples: 批量样本，格式为 dict of lists
            rank: 分布式处理的进程排名

        返回:
            批量输出样本，格式为 dict of lists
        """
        input_keys = samples.keys()
        num_samples = len(samples[next(iter(input_keys))])
        output_keys = input_keys | {self.query_key, self.response_key}
        output_samples = {key: [] for key in output_keys}

        for i in range(num_samples):
            # 提取当前样本的文本
            # samples 是 dict of lists 格式，samples[self.text_key] 是一个列表
            text_list = samples.get(self.text_key, [])
            text = text_list[i] if i < len(text_list) else ""

            # 如果没有文本或缺少模型配置，根据expand_output决定处理方式
            if not text:
                logger.warning("样本中缺少或为空的 {self.text_key}")
                if self.expand_output:
                    # 展开模式：跳过没有QA的样本
                    continue
                else:
                    # 列表模式：保留样本但添加空QA列表
                    for input_k in input_keys:
                        output_samples[input_k].append(samples[input_k][i])
                    output_samples[self.query_key].append([])
                    output_samples[self.response_key].append([])
                    continue

            # 检查是否提供了必需的模型配置
            if (
                not self.synth_model
                or not self.synth_endpoint
                or not self.synth_api_key
            ):
                logger.warning(
                    f"缺少生成QAs所需的必要模型配置。"
                    f"需要 synth_model='{self.synth_model}', synth_endpoint='{self.synth_endpoint}', "
                    f"和 synth_api_key={'提供' if self.synth_api_key else '缺失'}。"
                    f"返回空的QA列表。"
                )
                if self.expand_output:
                    # 展开模式：跳过没有QA的样本
                    continue
                else:
                    # 列表模式：保留样本但添加空QA列表
                    for input_k in input_keys:
                        output_samples[input_k].append(samples[input_k][i])
                    output_samples[self.query_key].append([])
                    output_samples[self.response_key].append([])
                    continue

            # 使用 GraphGen 生成 QA 对
            try:
                qa_results = self._process_with_graphgen(text)
            except Exception as e:
                logger.error(f"使用GraphGen处理样本时出错: {e}")
                # 出错时根据expand_output决定处理方式
                if self.expand_output:
                    # 展开模式：跳过出错的样本
                    continue
                else:
                    # 列表模式：保留样本但添加空QA列表
                    for input_k in input_keys:
                        output_samples[input_k].append(samples[input_k][i])
                    output_samples[self.query_key].append([])
                    output_samples[self.response_key].append([])
                    continue

            # 解析 QA 结果
            questions = []
            answers = []
            for qa in qa_results:
                if isinstance(qa, dict):
                    # 从 messages 中提取 question 和 answer
                    messages = qa.get("messages", [])
                    if messages and len(messages) >= 2:
                        user_msg = next(
                            (
                                msg
                                for msg in messages
                                if msg.get("role") in ["user", "human"]
                            ),
                            {},
                        )
                        assistant_msg = next(
                            (msg for msg in messages if msg.get("role") == "assistant"),
                            {},
                        )
                        question = user_msg.get("content", "")
                        answer = assistant_msg.get("content", "")

                        if question and answer:
                            questions.append(question)
                            answers.append(answer)
                    else:
                        # 尝试直接获取 question 和 answer 字段
                        question = (
                            qa.get("question", "")
                            or qa.get("Question", "")
                            or qa.get("user", "")
                        )
                        answer = (
                            qa.get("answer", "")
                            or qa.get("Answer", "")
                            or qa.get("assistant", "")
                        )

                        if question and answer:
                            questions.append(question)
                            answers.append(answer)

            # 如果没有生成 QA，根据expand_output决定处理方式
            if not questions:
                logger.warning("样本未生成QA对")
                if self.expand_output:
                    # 展开模式：跳过没有QA的样本
                    continue
                else:
                    # 列表模式：保留样本但添加空QA列表
                    for input_k in input_keys:
                        output_samples[input_k].append(samples[input_k][i])
                    output_samples[self.query_key].append([])
                    output_samples[self.response_key].append([])
                    continue

            # 根据 expand_output 决定输出格式
            if self.expand_output:
                # 展开模式：每个 QA 对成为一个独立样本
                for q, a in zip(questions, answers, strict=False):
                    for input_k in input_keys:
                        output_samples[input_k].append(samples[input_k][i])
                    output_samples[self.query_key].append(q)
                    output_samples[self.response_key].append(a)
            else:
                # 列表模式：所有 QA 对存储在单个样本中
                for input_k in input_keys:
                    output_samples[input_k].append(samples[input_k][i])
                output_samples[self.query_key].append(questions)
                output_samples[self.response_key].append(answers)

        return output_samples

    def process_single(self, sample, rank=None):
        """
        处理单个样本以生成QA对（已弃用，建议使用批处理模式）。

        注意：当 expand_output=True 时，此方法只返回第一个 QA 对。
        如需获取所有生成的 QA 对，请使用批处理模式（默认启用）。
        在批处理模式下，操作符会自动使用 process_batched 方法。

        参数:
            sample: 包含文本字段的输入样本
            rank: 分布式处理的进程排名

        返回:
            包含query/response字段的处理后样本，其中包含QA对。
        """
        # 提取输入文本
        text = sample.get(self.text_key, "")
        if not text:
            logger.warning(f"样本中缺少或为空的 {self.text_key}")
            sample[self.query_key] = []
            sample[self.response_key] = []
            return sample

        # 检查是否提供了必需的模型配置
        if not self.synth_model or not self.synth_endpoint or not self.synth_api_key:
            logger.warning(
                f"缺少生成QAs所需的必要模型配置。"
                f"需要 synth_model='{self.synth_model}', synth_endpoint='{self.synth_endpoint}', "
                f"和 synth_api_key={'提供' if self.synth_api_key else '缺失'}。"
                f"返回空的QA列表。"
            )
            sample[self.query_key] = []
            sample[self.response_key] = []
            return sample

        # 使用GraphGen生成QA对
        try:
            qa_results = self._process_with_graphgen(text)
        except Exception as e:
            logger.error(f"使用GraphGen处理样本时出错: {e}")
            # 出错时返回带有空QA字段的原始样本
            sample[self.query_key] = []
            sample[self.response_key] = []
            return sample

        # 提取问题和答案
        questions = []
        answers = []

        logger.info(f"来自GraphGen的原始qa_results: {qa_results}")

        for qa in qa_results:
            if isinstance(qa, dict):
                logger.info(f"处理qa字典: {qa}")
                # 简单格式处理 - 直接使用question和answer字段
                question = qa.get("question", "")
                answer = qa.get("answer", "")

                # 如果上面没找到，则尝试从messages中提取
                if not question and not answer:
                    messages = qa.get("messages", [])
                    if messages and len(messages) >= 2:
                        # 查找用户和助手角色
                        user_msg = next(
                            (
                                msg
                                for msg in messages
                                if msg.get("role") in ["user", "human"]
                            ),
                            {},
                        )
                        assistant_msg = next(
                            (msg for msg in messages if msg.get("role") == "assistant"),
                            {},
                        )
                        question = user_msg.get("content", "")
                        answer = assistant_msg.get("content", "")

                    # 如果还是没找到，尝试其他可能的字段
                    if not question and not answer:
                        question = qa.get("Question", "") or qa.get("user", "")
                        answer = qa.get("Answer", "") or qa.get("assistant", "")

                logger.info(
                    f"解析的问题: '{question[:50]}...' 和答案: '{answer[:50]}...'"
                )

                if question and answer:
                    questions.append(question)
                    answers.append(answer)
            else:
                logger.warning(f"意外的qa格式，不是字典: {qa}")

        logger.info(f"最终解析的问题数量: {len(questions)}, 答案数量: {len(answers)}")

        if not questions:
            logger.warning("样本未生成QA对")
            sample[self.query_key] = []
            sample[self.response_key] = []
            return sample

        # 处理两个输出模式
        if self.expand_output:
            # 展开为多个样本（每个QA对一个样本）
            samples = []
            for q, a in zip(questions, answers, strict=False):
                new_sample = sample.copy()
                new_sample[self.query_key] = q
                new_sample[self.response_key] = a
                samples.append(new_sample)
            # 返回第一个样本（映射器期望返回单个样本）
            return samples[0] if samples else sample
        else:
            # 返回包含QA列表的单个样本
            sample[self.query_key] = questions
            sample[self.response_key] = answers
            return sample
