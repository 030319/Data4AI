# yapf: disable
import asyncio
from copy import deepcopy

from data_juicer.config import get_init_configs, prepare_side_configs
from data_juicer.core.data.dj_dataset import nested_query
from data_juicer.utils.constant import JobRequiredKeys
from jsonargparse import dict_to_namespace
from loguru import logger

from data_juicer_sandbox.context_infos import ContextInfos, JobInfos
from data_juicer_sandbox.factories import (
    data_analyzer_factory,
    data_evaluator_factory,
    data_executor_factory,
    data_pool_manipulator_factory,
    general_data_executor_factory,
    general_probe_factory,
    model_evaluator_factory,
    model_infer_evaluator_factory,
    model_infer_executor_factory,
    model_train_executor_factory,
)
from data_juicer_sandbox.utils import add_iter_subdir_to_paths


class BaseHook:

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        self.job_cfg = job_cfg
        self.watcher = watcher

        self.hook_type = job_cfg.get(JobRequiredKeys.hook.value)

        self.input_mapping = job_cfg.get(JobRequiredKeys.input.value, {})
        self.output_keys = job_cfg.get(JobRequiredKeys.output.value, None)
        if self.output_keys and not isinstance(self.output_keys, list):
            self.output_keys = [self.output_keys]
        self.local_settings = job_cfg.get(JobRequiredKeys.local.value, {})

        self.meta_name = job_cfg.get(JobRequiredKeys.meta_name.value, 'anonymous_meta_name')
        self.dj_cfg = job_cfg.get(JobRequiredKeys.dj_configs.value, None)
        self.inited_dj_cfg = None
        self.extra_cfg = job_cfg.get(JobRequiredKeys.extra_configs.value, None)

        self.curr_iter = None

    def run(self, context_infos: ContextInfos):
        self.curr_iter = context_infos.iter

        self._input_updating_hook(context_infos)
        if self.inited_dj_cfg and 'export_path' in self.inited_dj_cfg:
            self.inited_dj_cfg['export_path'] = add_iter_subdir_to_paths(
                [self.inited_dj_cfg['export_path']], self.curr_iter)[0]
        if self.extra_cfg and 'export_path' in self.extra_cfg:
            if isinstance(self.extra_cfg['export_path'], list):
                self.extra_cfg['export_path'] = add_iter_subdir_to_paths(
                    self.extra_cfg['export_path'], self.curr_iter)
            else:
                self.extra_cfg['export_path'] = add_iter_subdir_to_paths(
                    [self.extra_cfg['export_path']], self.curr_iter)[0]

        outputs = self.hook()

        if outputs:
            return self._output_recording_hook(outputs)
        else:
            return None

    def _input_updating_hook(self, context_infos: ContextInfos):
        self.specify_dj_and_extra_configs(allow_fail=True)

        prev_dj_cfg = deepcopy(self.dj_cfg) if self.dj_cfg else None
        prev_extra_cfg = deepcopy(self.extra_cfg) if self.extra_cfg else None

        logger.debug(f"Previous DJ Cfg: {prev_dj_cfg}")
        logger.debug(f"Previous Extra Cfg: {prev_extra_cfg}")
        logger.debug(f"Local Settings: {self.local_settings}")
        logger.debug(f"Input Mappings: {self.input_mapping}")

        for key, value in self.local_settings.items():
            key_to_updated_parts = key.split('.')
            cfg_type = key_to_updated_parts[0]
            if cfg_type == JobRequiredKeys.dj_configs.value:
                target_config = self.dj_cfg
            elif cfg_type == JobRequiredKeys.extra_configs.value:
                target_config = self.extra_cfg
            else:
                raise ValueError(f'The key {cfg_type} to update is not supported.')
            key_to_updated_parts = key_to_updated_parts[1:]
            if len(key_to_updated_parts) > 0:
                if len(key_to_updated_parts) > 1:
                    target_config = nested_query(target_config, '.'.join(key_to_updated_parts[:-1]))
                target_config[key_to_updated_parts[-1]] = value
            else:
                if cfg_type == JobRequiredKeys.dj_configs.value:
                    self.dj_cfg = value
                elif cfg_type == JobRequiredKeys.extra_configs.value:
                    self.extra_cfg = value

        for key_to_updated, key_in_history in self.input_mapping.items():
            key_to_updated_parts = key_to_updated.split('.')
            key_in_history_parts = key_in_history.split('.')
            history_job_infos = context_infos
            if key_in_history_parts[0] == '-1':
                if len(key_in_history_parts) <= 1:
                    raise ValueError(f'Need to specify the job result keys precisely for inputs to '
                                     f'find the target values. Only got [{key_in_history}].')
                if len(context_infos) == 0:
                    raise ValueError(f'Cannot find the previous non-empty job infos for [{key_in_history}].')
                history_job_infos = context_infos.get_the_last_job_infos()
                key_in_history_parts = key_in_history_parts[1:]
            target_value = history_job_infos['.'.join(key_in_history_parts)]
            cfg_type = key_to_updated_parts[0]
            if cfg_type == JobRequiredKeys.dj_configs.value:
                target_config = self.dj_cfg
            elif cfg_type == JobRequiredKeys.extra_configs.value:
                target_config = self.extra_cfg
            else:
                raise ValueError(f'The key {key_to_updated_parts[0]} to update is not supported.')
            key_to_updated_parts = key_to_updated_parts[1:]
            if len(key_to_updated_parts) > 0:
                if len(key_to_updated_parts) > 1:
                    target_config = nested_query(target_config, '.'.join(key_to_updated_parts[:-1]))
                target_config[key_to_updated_parts[-1]] = target_value
            else:
                if cfg_type == JobRequiredKeys.dj_configs.value:
                    self.dj_cfg = target_value
                elif cfg_type == JobRequiredKeys.extra_configs.value:
                    self.extra_cfg = target_value

        if self.dj_cfg != prev_dj_cfg or self.extra_cfg != prev_extra_cfg:
            logger.info('Configs are updated according to input and local settings. Re-initializing them...')
            self.specify_dj_and_extra_configs()

    def _output_recording_hook(self, outputs):
        if isinstance(outputs, tuple):
            outputs = list(outputs)
        else:
            if isinstance(outputs, list) and len(outputs) == 1:
                outputs = outputs[0]
            outputs = [outputs]
        if self.output_keys is None:
            self.output_keys = list(range(len(outputs)))
        if len(outputs) != len(self.output_keys):
            raise ValueError(
                f'## HOOK [{self.hook_type}]: The number of outputs does not match the number of output keys. '
                f'Expected {len(self.output_keys)} but got {len(outputs)}'
            )
        curr_job_infos = JobInfos(self.meta_name, self.output_keys, outputs)
        return curr_job_infos

    def hook(self, **kwargs):
        raise NotImplementedError

    def specify_dj_and_extra_configs(self, allow_fail=False):
        if self.dj_cfg:
            prev_dj_cfg = self.dj_cfg
            prev_inited_dj_cfg = self.inited_dj_cfg
            try:
                logger.info('Parsing Data-Juicer configs in the job.')
                self.dj_cfg = prepare_side_configs(self.dj_cfg)
                self.inited_dj_cfg = get_init_configs(self.dj_cfg)
                self.dj_cfg = dict_to_namespace(self.dj_cfg)
            except Exception as e:
                if allow_fail:
                    self.dj_cfg = prev_dj_cfg
                    self.inited_dj_cfg = prev_inited_dj_cfg
                else:
                    raise e

        if self.extra_cfg:
            prev_extra_cfg = self.extra_cfg
            try:
                logger.info('Parsing extra configs in the job.')
                self.extra_cfg = prepare_side_configs(self.extra_cfg)
                self.extra_cfg = dict_to_namespace(self.extra_cfg)
            except Exception as e:
                if allow_fail:
                    self.extra_cfg = prev_extra_cfg
                else:
                    raise e


# ==============================================================================
# Probe Hooks
# ==============================================================================

class ProbeViaAnalyzerHook(BaseHook):
    """Probe dataset via Data-Juicer Analyzer."""

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(ProbeViaAnalyzerHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    @staticmethod
    def _count_jsonl_lines(path) -> int:
        """返回 JSONL 文件的非空行数，文件不存在时返回 0。"""
        import os
        if not path or not os.path.exists(path):
            return 0
        count = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def hook(self, **kwargs):
        # ── 空文件保护：数据集为空时跳过分析，避免 SchemaInferenceError ──────
        dataset_path = None
        if self.inited_dj_cfg:
            if isinstance(self.inited_dj_cfg, dict):
                dataset_path = self.inited_dj_cfg.get('dataset_path')
            else:
                dataset_path = getattr(self.inited_dj_cfg, 'dataset_path', None)

        if self._count_jsonl_lines(dataset_path) == 0:
            logger.warning(
                f"⚠️ [ProbeViaAnalyzerHook] Dataset is empty at [{dataset_path}]. "
                f"Skipping analysis to avoid SchemaInferenceError."
            )
            # 返回 dataset_path 本身（与正常路径一致），让流水线继续
            return dataset_path

        analyzer = data_analyzer_factory(self.inited_dj_cfg)
        logger.info('Begin to analyze data')
        analyzer.run()
        analyzer_res = analyzer.overall_result
        string_rows = ['unique', 'top', 'freq']
        for row_name in string_rows:
            if row_name in analyzer_res.index:
                analyzer_res = analyzer_res.drop(row_name)
        self.watcher.watch(analyzer_res, self.meta_name)
        return analyzer.exporter.export_path


class ProbeViaModelInferHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(ProbeViaModelInferHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        data_executor = data_executor_factory(self.inited_dj_cfg)
        model_infer_executor = model_infer_evaluator_factory(self.extra_cfg)
        sampled_data = data_executor.sample_data(
            sample_ratio=self.inited_dj_cfg.data_probe_ratio,
            sample_algo=self.inited_dj_cfg.data_probe_algo,
        )
        res_type, infer_res = model_infer_executor.run(
            model_infer_executor.model_config['type'], sampled_data)
        self.watcher.watch(infer_res, self.meta_name)
        return infer_res


class GeneralProbeHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(GeneralProbeHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        data_probe = general_probe_factory(self.extra_cfg)
        logger.info('Begin to probe data.')
        ret = data_probe.run()
        return ret


# ==============================================================================
# Recipe Refinement Hooks
# ==============================================================================

class RefineRecipeViaKSigmaHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(RefineRecipeViaKSigmaHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        path_k_sigma_recipe = self.extra_cfg.path_k_sigma_recipe
        from data_juicer.tools.hpo.execute_hpo_3sigma import modify_recipe_k_sigma
        modify_recipe_k_sigma(self.dj_cfg, self.watcher.query(self.meta_name), path_k_sigma_recipe)
        return path_k_sigma_recipe


class PPLController:
    """
    强收敛控制器：
    - 趋势驱动
    - 无变化时强制探索
    """

    def __init__(self, state=None):
        if state and "prev_ppl" in state:
            self.prev_ppl = state["prev_ppl"]
        else:
            self.prev_ppl = None

    def compute_factor(self, current_ppl: float) -> float:

        if self.prev_ppl is None:
            self.prev_ppl = current_ppl
            return 1.0

        diff = current_ppl - self.prev_ppl

        if abs(diff) < 0.5:
            factor = 1.2   # 强制跳（解决"卡住"）
        elif diff > 0:
            factor = 0.9   # PPL 变差 → 放宽
        else:
            factor = 1.1   # PPL 变好 → 收紧

        factor = max(0.8, min(1.3, factor))

        logger.info(
            f"[PPLController] prev={self.prev_ppl:.2f}, curr={current_ppl:.2f}, "
            f"diff={diff:.2f}, factor={factor:.3f}"
        )

        self.prev_ppl = current_ppl
        return factor

    def to_dict(self):
        return {"prev_ppl": self.prev_ppl}


class RefineRecipeViaModelFeedbackHook(BaseHook):
    """
    根据上一轮的 perplexity 调整 recipe 参数，形成真正的迭代闭环。

    迭代闭环设计：
      iter 1：base = k_sigma 输出（无前序 PPL），直接 fallback 复制
      iter N：base = 上一轮自己的输出 final_recipe_iter_{N-1}.yaml
              在此基础上根据 PPL factor 调整，输出 final_recipe_iter_N.yaml

    这样每轮的参数都在前一轮的基础上累积调整，而不是每次都从 k_sigma 重新开始。
    """

    def hook(self, **kwargs):

        if self.dj_cfg is None:
            logger.warning("⚠️ dj_cfg is None → reload")
            self.specify_dj_and_extra_configs()

        prev_ppl = self._load_prev_ppl()
        output_path = self._get_output_path()

        if prev_ppl is None:
            # iter 1：没有前序 PPL，以当前 dj_cfg（k_sigma 输出）为基础直接保存
            logger.warning("⚠️ Iter1: no previous PPL, saving k_sigma recipe as-is")
            return self._fallback_recipe(output_path)

        logger.info(f"📊 Loaded PPL = {prev_ppl:.4f}  (iter={self.curr_iter})")

        controller = self._load_controller()
        factor     = controller.compute_factor(prev_ppl)
        self._save_controller(controller)

        # ── 关键：base 是上一轮自己的输出，而不是当轮 k_sigma 的输出 ──────
        # 这样每轮调整都在前一轮结果的基础上累积，形成真正的迭代优化。
        prev_output_path = self._get_prev_output_path()

        import yaml
        if prev_output_path and prev_output_path.exists() if hasattr(prev_output_path, 'exists') else \
           prev_output_path and __import__('os').path.exists(prev_output_path):
            logger.info(f"📂 Loading base recipe from previous iter: {prev_output_path}")
            with open(prev_output_path, "r") as f:
                base_cfg = yaml.safe_load(f)
            # 原始类型直接从 YAML 文件读取，100% 准确
            original_types = self._extract_param_types(base_cfg)
        else:
            # 上一轮输出不存在（理论上不会发生），退化为当前 dj_cfg
            logger.warning(f"⚠️ Previous output not found: {prev_output_path}, using current dj_cfg")
            from jsonargparse import namespace_to_dict
            base_cfg = namespace_to_dict(self.dj_cfg) \
                if not isinstance(self.dj_cfg, dict) else deepcopy(self.dj_cfg)
            original_types = self._extract_param_types(base_cfg)

        refined_cfg = self._adjust_recipe(base_cfg, factor, original_types)

        # 调试日志
        for op in refined_cfg.get("process", []):
            op_name = next(iter(op), None)
            params = op.get(op_name) or {}
            if params:
                logger.debug(f"  [{op_name}]: {params}")

        self._save_yaml(refined_cfg, output_path)
        logger.info(f"💾 Saved refined recipe → {output_path}  (factor={factor:.3f})")
        return output_path

    # ──────────────────────────────────────────────────────────────────────────
    # 从 YAML dict 中提取每个参数的原始类型
    # 返回 { op_name: { param_name: type } }
    # ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _extract_param_types(cfg: dict) -> dict:
        original_types = {}
        for op in cfg.get("process", []):
            if not isinstance(op, dict):
                continue
            op_name = next(iter(op), None)
            if op_name is None:
                continue
            params = op.get(op_name) or {}
            if not isinstance(params, dict):
                continue
            original_types[op_name] = {
                k: type(v)
                for k, v in params.items()
                if not isinstance(v, (str, bool)) and v is not None
            }
        return original_types

    # ──────────────────────────────────────────────────────────────────────────
    # 核心调整逻辑
    # ──────────────────────────────────────────────────────────────────────────
    def _adjust_recipe(self, cfg: dict, factor: float, original_types: dict) -> dict:
        """
        遍历 process list，根据参数名语义调整数值，根据原始类型决定是否转回 int。

        调整策略：
          - 含 'ratio'      → adjust_ratio，结果限制在 [0.0, 1.0]
          - 含 'threshold'  → adjust_numeric(scale=0.1)；
                              含 'jaccard' 时额外限制在 [0.0, 1.0]
          - 其他数值        → adjust_numeric(scale=0.05)

        类型保持（从 YAML 文件读取，无需硬编码参数名）：
          - 原始类型为 int  → int(max(1, round(adjusted_value)))
          - 原始类型为 float → 保持 float
        """

        def is_number(x):
            return isinstance(x, (int, float)) and not isinstance(x, bool)

        def adjust_numeric(v, scale=0.05):
            delta = v * scale
            return v + delta if factor > 1 else v - delta

        def adjust_ratio(v):
            delta = 0.05
            v = v + delta if factor > 1 else v - delta
            return max(0.0, min(1.0, v))

        def enforce_type(new_v, orig_type):
            if orig_type is int:
                return int(max(1, round(new_v)))
            return new_v

        for op in cfg.get("process", []):
            if not isinstance(op, dict):
                continue

            op_name = next(iter(op), None)
            if op_name is None:
                continue

            params = op.get(op_name) or {}
            if not isinstance(params, dict) or not params:
                logger.debug(f"⏭️ Skip [{op_name}]: empty or non-dict params")
                continue

            op_original_types = original_types.get(op_name, {})
            new_params = {}

            for k, v in params.items():
                try:
                    if isinstance(v, (str, bool)) or v is None:
                        new_params[k] = v
                        continue
                    if not is_number(v):
                        new_params[k] = v
                        continue

                    # 根据参数名语义调整
                    if "ratio" in k:
                        new_v = adjust_ratio(v)
                    elif "threshold" in k:
                        new_v = adjust_numeric(v, scale=0.1)
                        if "jaccard" in k:
                            new_v = max(0.0, min(1.0, new_v))
                    else:
                        new_v = adjust_numeric(v, scale=0.05)

                    # 根据原始类型决定是否转回 int
                    orig_type = op_original_types.get(k, type(v))
                    new_v = enforce_type(new_v, orig_type)

                    new_params[k] = new_v
                    if new_v != v:
                        logger.info(
                            f"  [{op_name}] {k}: {v} → {new_v} "
                            f"(type={orig_type.__name__}, factor={factor:.3f})"
                        )

                except Exception as e:
                    logger.warning(f"⚠️ Skip param {k}={v} in [{op_name}], err={e}")
                    new_params[k] = v

            op[op_name] = new_params

        logger.info(f"🔧 Recipe adjusted with factor={factor:.3f}")
        return cfg

    # ─────────────────────────────────────────────────────────────────────────

    def _get_output_path(self) -> str:
        import os
        base = self.extra_cfg.path_model_feedback_recipe
        path = os.path.join(
            os.path.dirname(base),
            f"iter_{self.curr_iter}",
            os.path.basename(base),
        )
        return path

    def _get_prev_output_path(self):
        """返回上一轮自己输出的 recipe 路径（iter_{N-1}），用于累积迭代。"""
        import os
        if self.curr_iter <= 1:
            return None
        base = self.extra_cfg.path_model_feedback_recipe
        path = os.path.join(
            os.path.dirname(base),
            f"iter_{self.curr_iter - 1}",
            os.path.basename(base),
        )
        return path

    def _load_controller(self):
        import os, json
        path = "/mnt/lhb/outputs/outputs1_new/demo-sandbox/controller_state.json"
        if not os.path.exists(path):
            return PPLController()
        try:
            with open(path) as f:
                return PPLController(json.load(f))
        except Exception:
            return PPLController()

    def _save_controller(self, ctrl):
        import json, os
        path = "/mnt/lhb/outputs/outputs1_new/demo-sandbox/controller_state.json"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(ctrl.to_dict(), f, indent=2)

    def _load_prev_ppl(self):
        import os, json
        if self.curr_iter <= 1:
            return None
        path = f"/mnt/lhb/outputs/outputs1_new/demo-sandbox/iter_{self.curr_iter - 1}/eval_results.json"
        if not os.path.exists(path):
            return None
        with open(path) as f:
            return float(json.load(f).get("perplexity"))

    def _save_yaml(self, cfg, path):
        import yaml, os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    def _fallback_recipe(self, output_path: str) -> str:
        """iter 1 fallback：以当前 dj_cfg（k_sigma 输出）为基础直接保存。"""
        from jsonargparse import namespace_to_dict
        base_cfg = namespace_to_dict(self.dj_cfg) \
            if not isinstance(self.dj_cfg, dict) else deepcopy(self.dj_cfg)
        self._save_yaml(base_cfg, output_path)
        logger.info(f"💾 Fallback recipe saved → {output_path}")
        return output_path


# ==============================================================================
# Data Execution Hooks
# ==============================================================================

class ProcessDataHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(ProcessDataHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    @staticmethod
    def _count_lines(path) -> int:
        """返回文件的非空行数，文件不存在时返回 0。"""
        import os
        if not path or not os.path.exists(path):
            return 0
        count = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def _find_prev_export_path(self, export_path: str):
        """推断上一轮（iter_{N-1}）的 export_path，用于空文件回退。"""
        if not export_path:
            return None
        # export_path 形如 .../iter_N/xxx.jsonl，替换 iter_N → iter_{N-1}
        parts = export_path.replace('\\', '/').split('/')
        for i, part in enumerate(parts):
            if part.startswith('iter_'):
                try:
                    n = int(part.split('_')[1])
                    if n <= 1:
                        return None
                    parts[i] = f'iter_{n - 1}'
                    return '/'.join(parts)
                except ValueError:
                    pass
        return None

    def hook(self, **kwargs):
        import os, shutil

        data_executor = data_executor_factory(self.inited_dj_cfg)
        logger.info('Begin to process the data with given dj recipe')
        data_executor.run()

        # inited_dj_cfg 在 BaseHook.run() 里已经被 add_iter_subdir_to_paths 改成
        # iter_N 子目录路径，这里取的是实际写入的路径。
        # inited_dj_cfg 是 dict，用 get() 访问。
        if isinstance(self.inited_dj_cfg, dict):
            export_path = self.inited_dj_cfg.get('export_path')
        else:
            export_path = getattr(self.inited_dj_cfg, 'export_path', None)

        try:
            size = os.path.getsize(export_path)
            logger.info(f"📦 Dataset size: {size} bytes at {export_path}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to get dataset size: {e}")

        # ── 空文件保护：若处理后数据为空，回退到上一轮的输出 ──────────────
        line_count = self._count_lines(export_path)
        if line_count == 0:
            logger.warning(
                f"⚠️ Processed dataset is empty (0 records) at: {export_path}. "
                f"Filters may be too aggressive. Attempting fallback to previous iter data."
            )
            prev_path = self._find_prev_export_path(export_path)
            if prev_path and os.path.exists(prev_path) and self._count_lines(prev_path) > 0:
                os.makedirs(os.path.dirname(export_path), exist_ok=True)
                shutil.copy2(prev_path, export_path)
                logger.warning(
                    f"⚠️ Fallback applied: copied previous iter data "
                    f"from [{prev_path}] to [{export_path}]. "
                    f"Consider relaxing filter thresholds."
                )
            else:
                raise RuntimeError(
                    f"Processed dataset is empty at [{export_path}] and no valid fallback "
                    f"was found at [{prev_path}]. Pipeline cannot continue."
                )
        else:
            logger.info(f"✅ Processed dataset contains {line_count} records.")

        logger.info(f"Processed data exported to: {export_path}")
        return export_path


class DataPoolManipulationHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(DataPoolManipulationHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        data_pool_manipulator = data_pool_manipulator_factory(self.extra_cfg)
        logger.info('Begin to manipulate data pools.')
        ret = data_pool_manipulator.run()
        return ret


class GeneralDataExecutorHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(GeneralDataExecutorHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        data_executor = general_data_executor_factory(self.extra_cfg)
        logger.info('Begin to execute general data executor.')
        ret = data_executor.run()
        return ret


# ==============================================================================
# Model Hooks
# ==============================================================================

class TrainModelHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(TrainModelHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        model_trainer = model_train_executor_factory(self.extra_cfg, watcher=self.watcher)
        logger.info('Begin to train the model with given model config')
        ret = asyncio.run(model_trainer.run(model_trainer.model_config['type'], **kwargs))
        return ret


class InferModelHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(InferModelHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        model_infer = model_infer_executor_factory(self.extra_cfg, watcher=self.watcher)
        logger.info('Begin to infer the model with given model config')
        ret = asyncio.run(model_infer.run(model_infer.model_config['type'], **kwargs))
        return ret


# ==============================================================================
# Evaluation Hooks
# ==============================================================================

class EvaluateDataHook(BaseHook):

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(EvaluateDataHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        data_evaluator = data_evaluator_factory(self.extra_cfg)
        logger.info('Begin to evaluate the data with given evaluator config')
        eval_res = data_evaluator.run(eval_type='data', **kwargs)
        self.watcher.watch(eval_res, self.meta_name)
        return eval_res


class EvaluateModelHook(BaseHook):
    """
    运行模型评估，解析 perplexity，写入
    ./outputs/demo-sandbox/iter_{N}/eval_results.json
    供下一轮 RefineRecipeViaModelFeedbackHook 读取。
    """

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(EvaluateModelHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        import json, os

        model_evaluator = model_evaluator_factory(self.extra_cfg)
        eval_res        = model_evaluator.run(kwargs)

        self.watcher.watch(eval_res, self.meta_name)

        perplexity = self._parse_perplexity(eval_res)
        if perplexity is None:
            raise ValueError(f"Perplexity is None! eval_res={eval_res}")
        perplexity = float(perplexity)

        result_file = f"/mnt/lhb/outputs/outputs1_new/demo-sandbox/iter_{self.curr_iter}/eval_results.json"
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        with open(result_file, "w") as f:
            json.dump({"perplexity": perplexity, "raw": str(eval_res)}, f, indent=2)

        logger.info(f"✅  Saved perplexity={perplexity:.4f} → {result_file}")
        return perplexity

    @staticmethod
    def _parse_perplexity(eval_res) -> float | None:
        if isinstance(eval_res, (int, float)):
            return eval_res
        if isinstance(eval_res, tuple):
            return eval_res[0]
        if isinstance(eval_res, dict):
            return (
                eval_res.get("perplexity")
                or eval_res.get("metrics", {}).get("perplexity")
            )
        return None


# ==============================================================================
# Hook Registry
# ==============================================================================

HOOK_MAPPING = {
    # Probe
    'ProbeViaAnalyzerHook':              ProbeViaAnalyzerHook,
    'ProbeViaModelInferHook':            ProbeViaModelInferHook,
    'GeneralProbeHook':                  GeneralProbeHook,
    # Recipe Refinement
    'RefineRecipeViaKSigmaHook':         RefineRecipeViaKSigmaHook,
    'RefineRecipeViaModelFeedbackHook':  RefineRecipeViaModelFeedbackHook,
    # Data Execution
    'ProcessDataHook':                   ProcessDataHook,
    'DataPoolManipulationHook':          DataPoolManipulationHook,
    'GeneralDataExecutorHook':           GeneralDataExecutorHook,
    # Model
    'TrainModelHook':                    TrainModelHook,
    'InferModelHook':                    InferModelHook,
    # Evaluation
    'EvaluateDataHook':                  EvaluateDataHook,
    'EvaluateModelHook':                 EvaluateModelHook,
}


def register_hook(job_cfg, watcher):
    if job_cfg.hook not in HOOK_MAPPING:
        raise ValueError(f'Undefined hook: [{job_cfg.hook}].')
    return HOOK_MAPPING[job_cfg.hook](job_cfg, watcher)
