# yapf: disable
import asyncio
import json
import os
from copy import deepcopy
from datetime import datetime

from data_juicer.config import get_init_configs, prepare_side_configs
from data_juicer.core.data.dj_dataset import nested_query
from data_juicer.utils.constant import JobRequiredKeys
from jsonargparse import dict_to_namespace
from loguru import logger

from data_juicer_sandbox.context_infos import ContextInfos, GlobalContextInfos, JobInfos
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

    def __init__(self, job_cfg, watcher, pipeline_name=None, work_dir=None, *args, **kwargs):
        self.job_cfg = job_cfg
        self.watcher = watcher
        self.pipeline_name = pipeline_name  # 新增：用于状态管理
        self.work_dir = work_dir  # 新增：用于保存 checkpoint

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

        # ========== 新增：检查是否已完成 ==========
        if self.pipeline_name:
            existing_job_info = context_infos.get_job_info(
                pipeline_name=self.pipeline_name,
                meta_name=self.meta_name
            )

            if existing_job_info and existing_job_info.status == 'completed':
                logger.info(f"Job [{self.meta_name}] already completed. Skip!")
                return existing_job_info

        # ========== 新增：标记为运行中 ==========
        if self.pipeline_name and self.work_dir:
            job_info = JobInfos(
                meta_name=self.meta_name,
                status='running',
                start_time=datetime.now().isoformat()
            )
            context_infos.update_job_info(self.pipeline_name, job_info)
            self._save_checkpoint(context_infos)

        try:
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

            # ========== 新增：标记为完成 ==========
            if outputs:
                job_info = self._output_recording_hook(outputs)
                job_info.status = 'completed'
                job_info.end_time = datetime.now().isoformat()
            else:
                job_info = JobInfos(
                    meta_name=self.meta_name,
                    status='completed',
                    end_time=datetime.now().isoformat()
                )

            # 更新 context_infos 中的 job 状态
            if self.pipeline_name and self.work_dir:
                context_infos.update_job_info(self.pipeline_name, job_info)
                self._save_checkpoint(context_infos)

            return job_info

        except Exception as e:
            # ========== 新增：标记为失败 ==========
            logger.error(f"Job [{self.meta_name}] failed with error: {str(e)}")
            job_info = JobInfos(
                meta_name=self.meta_name,
                status='failed',
                end_time=datetime.now().isoformat(),
                error_msg=str(e)
            )
            if self.pipeline_name and self.work_dir:
                context_infos.update_job_info(self.pipeline_name, job_info)
                self._save_checkpoint(context_infos)
            raise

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
                logger.info(f"🔍 Getting value from last job: {history_job_infos.meta_name}")
                logger.info(f"🔍 Available output keys: {history_job_infos.output_keys}")
                key_in_history_parts = key_in_history_parts[1:]
            target_value = history_job_infos['.'.join(key_in_history_parts)]
            logger.info(f"🔍 Input mapping: {key_to_updated} <- {key_in_history} = {target_value}")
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
        logger.info(f"🔍 Recording outputs for job [{self.meta_name}]")
        logger.info(f"🔍 Raw outputs: {outputs}")
        logger.info(f"🔍 Output keys: {self.output_keys}")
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
        logger.info(f"🔍 Created JobInfos with keys: {curr_job_infos.output_keys}, values: {curr_job_infos.outputs}")
        return curr_job_infos

    def _save_checkpoint(self, context_infos: ContextInfos):
        """实时保存 context_infos 到磁盘"""
        if not self.work_dir:
            return

        checkpoint_path = os.path.join(self.work_dir, "context_infos.json")

        # 读取现有的 global context
        if os.path.exists(checkpoint_path):
            try:
                with open(checkpoint_path, "r") as f:
                    global_infos_list = json.load(f)
                global_infos = GlobalContextInfos.from_list(global_infos_list)
            except Exception as e:
                logger.warning(f"Failed to load existing context_infos.json: {e}. Creating new one.")
                global_infos = GlobalContextInfos()
        else:
            global_infos = GlobalContextInfos()

        # 更新当前迭代的 context_infos
        if len(global_infos) > 0 and global_infos[-1].iter == context_infos.iter:
            global_infos.context_infos[-1] = context_infos  # 更新最后一个
        else:
            global_infos.record_context_infos(context_infos)  # 添加新的

        # 保存到磁盘
        try:
            with open(checkpoint_path, "w") as f:
                json.dump(global_infos.to_list(), f, indent=4)
            logger.debug(f"Checkpoint saved to {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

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
        os.makedirs(os.path.dirname(path_k_sigma_recipe), exist_ok=True)
        from data_juicer.tools.hpo.execute_hpo_3sigma import modify_recipe_k_sigma
        modify_recipe_k_sigma(self.dj_cfg, self.watcher.query(self.meta_name), path_k_sigma_recipe)
        return path_k_sigma_recipe


class MetricController:
    """
    改进的收敛控制器：
    - 动量平滑：看最近 3 轮的加权平均趋势，而不是只看相邻两轮
    - 质量感知：学习最优数据质量区间，根据质量偏离度调整
    - 降低调整幅度：从 ±10% 降低到 ±2%，避免过度震荡
    """

    def __init__(self, state=None):
        if state:
            self.history = state.get("history", [])  # [(metric, quality), ...]
            self.momentum = state.get("momentum", 0.0)
            self.prev_metric_name = state.get("prev_metric_name")
            self.optimal_quality = state.get("optimal_quality")
        else:
            self.history = []
            self.momentum = 0.0
            self.prev_metric_name = None
            self.optimal_quality = None

    def compute_factor(
        self,
        current_metric: float,
        current_quality: float = None,
        *,
        metric_name: str,
        higher_is_better: bool,
        stagnation_threshold: float,
    ) -> float:

        if self.prev_metric_name is not None and self.prev_metric_name != metric_name:
            logger.warning(
                f"[MetricController] metric switched: {self.prev_metric_name} -> {metric_name}, "
                "reset trend state."
            )
            self.history = []
            self.momentum = 0.0
            self.optimal_quality = None

        self.prev_metric_name = metric_name
        self.history.append((current_metric, current_quality))

        # 保留最近 10 轮历史
        if len(self.history) > 10:
            self.history = self.history[-10:]

        # ========== 方案 3：质量感知 ==========
        if current_quality is not None and len(self.history) >= 3:
            # 学习最优质量区间（取 accuracy 最高的前 3 个点的平均质量）
            valid_history = [(m, q) for m, q in self.history if q is not None]
            if len(valid_history) >= 3:
                sorted_by_metric = sorted(valid_history, key=lambda x: x[0], reverse=True)
                top_qualities = [q for _, q in sorted_by_metric[:3]]
                self.optimal_quality = sum(top_qualities) / len(top_qualities)
                logger.info(f"📊 [QualityAware] Optimal quality learned: {self.optimal_quality:.4f}")

            # 如果已经学到最优质量，根据质量偏离度调整
            if self.optimal_quality is not None:
                quality_deviation = abs(current_quality - self.optimal_quality)

                if quality_deviation < 0.05:
                    # 已经在最优区间 → 保持不变
                    factor = 1.0
                    logger.info(
                        f"✅ [QualityAware] Quality optimal ({current_quality:.3f} ≈ {self.optimal_quality:.3f}), "
                        f"hold steady"
                    )
                elif current_quality > self.optimal_quality:
                    # 质量过高（过度过滤）→ 放宽
                    factor = 0.98
                    logger.info(
                        f"⚠️ [QualityAware] Quality too high ({current_quality:.3f} > {self.optimal_quality:.3f}), "
                        f"loosen filters"
                    )
                else:
                    # 质量过低（过度宽松）→ 收紧
                    factor = 1.02
                    logger.info(
                        f"⚠️ [QualityAware] Quality too low ({current_quality:.3f} < {self.optimal_quality:.3f}), "
                        f"tighten filters"
                    )

                return factor

        # ========== 方案 1：动量平滑 ==========
        if len(self.history) < 2:
            # 第一轮，没有历史数据
            return 1.0

        # 计算平滑后的趋势（指数移动平均）
        if len(self.history) >= 3:
            # 看最近 3 轮的加权平均趋势
            weights = [0.5, 0.3, 0.2]  # 最近的权重更高
            smoothed_diff = sum(
                w * (self.history[-i][0] - self.history[-i-1][0])
                for i, w in enumerate(weights, 1)
            )
        else:
            # 只有 2 轮数据
            smoothed_diff = self.history[-1][0] - self.history[-2][0]

        # 更新动量（类似梯度下降的 momentum）
        self.momentum = 0.7 * self.momentum + 0.3 * smoothed_diff

        logger.info(
            f"[Momentum] smoothed_diff={smoothed_diff:.6f}, momentum={self.momentum:.6f}"
        )

        # 根据平滑后的趋势调整（幅度降低到 ±2%）
        if abs(self.momentum) < stagnation_threshold:
            # 趋势不明显 → 保持不变
            factor = 1.0
            logger.info(f"[Momentum] Stagnation detected, hold steady")
        elif self.momentum > 0:
            # 整体上升趋势 → 小幅收紧
            if higher_is_better:
                factor = 1.02  # accuracy 提升 → 收紧
            else:
                factor = 0.98  # perplexity 下降 → 放宽
        else:
            # 整体下降趋势 → 小幅放宽
            if higher_is_better:
                factor = 0.98  # accuracy 下降 → 放宽
            else:
                factor = 1.02  # perplexity 上升 → 收紧

        # 限制 factor 范围
        factor = max(0.95, min(1.05, factor))

        logger.info(
            f"[MetricController] metric={metric_name}, "
            f"curr={current_metric:.6f}, quality={current_quality:.4f if current_quality else 'N/A'}, "
            f"momentum={self.momentum:.6f}, factor={factor:.3f}"
        )

        return factor

    def to_dict(self):
        return {
            "history": self.history,
            "momentum": self.momentum,
            "prev_metric_name": self.prev_metric_name,
            "optimal_quality": self.optimal_quality,
        }


class BestRecipeManager:
    """
    方案 2：Best Recipe 保留 + 自动回退
    - 永远记住历史最佳配置
    - 连续 N 轮无改进时自动回退到最佳配置
    """

    def __init__(self, work_dir, patience=2, min_delta=0.003):
        self.work_dir = work_dir
        self.patience = patience  # 容忍 N 轮无改进
        self.min_delta = min_delta  # 最小改进阈值（0.3%）
        self.best_metric = 0.0
        self.best_quality = 0.0
        self.best_iter = 0
        self.best_recipe_path = None
        self.no_improvement_count = 0

    def update(self, recipe_path, metric, quality, iter_num):
        """每轮更新最佳记录"""
        import shutil
        import os

        # 提升超过 min_delta 才算真正改进
        if metric > self.best_metric + self.min_delta:
            self.best_metric = metric
            self.best_quality = quality
            self.best_iter = iter_num
            self.best_recipe_path = recipe_path
            self.no_improvement_count = 0

            # 保存最佳 recipe
            best_path = os.path.join(self.work_dir, "best_recipe.yaml")
            shutil.copy(recipe_path, best_path)
            logger.info(
                f"🏆 New best recipe! iter={iter_num}, "
                f"accuracy={metric:.4f}, quality={quality:.4f}"
            )
        else:
            self.no_improvement_count += 1
            logger.info(
                f"⚠️ No improvement for {self.no_improvement_count} iters "
                f"(current={metric:.4f}, best={self.best_metric:.4f})"
            )

    def should_rollback(self, current_metric):
        """连续 patience 轮未改进 → 回退到最佳配置"""
        if self.no_improvement_count >= self.patience and current_metric < self.best_metric - 0.01:
            logger.warning(
                f"🔄 Rollback triggered! No improvement for {self.no_improvement_count} iters. "
                f"Rolling back to best recipe (iter {self.best_iter}, accuracy={self.best_metric:.4f})"
            )
            return True
        return False

    def get_best_recipe_path(self):
        """返回最佳 recipe 路径"""
        import os
        return os.path.join(self.work_dir, "best_recipe.yaml")

    def to_dict(self):
        """序列化状态"""
        return {
            "best_metric": self.best_metric,
            "best_quality": self.best_quality,
            "best_iter": self.best_iter,
            "best_recipe_path": self.best_recipe_path,
            "no_improvement_count": self.no_improvement_count,
        }

    @classmethod
    def from_dict(cls, work_dir, state):
        """从状态恢复"""
        manager = cls(work_dir)
        manager.best_metric = state.get("best_metric", 0.0)
        manager.best_quality = state.get("best_quality", 0.0)
        manager.best_iter = state.get("best_iter", 0)
        manager.best_recipe_path = state.get("best_recipe_path")
        manager.no_improvement_count = state.get("no_improvement_count", 0)
        return manager

    def save_state(self, path):
        """保存状态到文件"""
        import json
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_state(cls, work_dir, path):
        """从文件加载状态"""
        import json
        import os
        if not os.path.exists(path):
            return cls(work_dir)
        try:
            with open(path) as f:
                state = json.load(f)
            return cls.from_dict(work_dir, state)
        except Exception as e:
            logger.warning(f"Failed to load BestRecipeManager state: {e}")
            return cls(work_dir)


class RefineRecipeViaModelFeedbackHook(BaseHook):
    """
    根据上一轮的评估指标（优先 accuracy，其次 perplexity）调整 recipe 参数，形成真正的迭代闭环。

    迭代闭环设计：
      iter 1：base = k_sigma 输出（无前序指标），直接 fallback 复制
      iter N：base = 上一轮自己的输出 final_recipe_iter_{N-1}.yaml
              在此基础上根据 metric factor 调整，输出 final_recipe_iter_N.yaml

    这样每轮的参数都在前一轮的基础上累积调整，而不是每次都从 k_sigma 重新开始。
    """

    def hook(self, **kwargs):

        if self.dj_cfg is None:
            logger.warning("⚠️ dj_cfg is None → reload")
            self.specify_dj_and_extra_configs()

        metric_info = self._load_prev_metric()
        output_path = self._get_output_path()

        if metric_info is None:
            logger.warning("⚠️ Iter1: no previous metric, saving k_sigma recipe as-is")
            return self._fallback_recipe(output_path)

        metric_name, prev_metric = metric_info
        logger.info(f"📊 Loaded {metric_name} = {prev_metric:.6f}  (iter={self.curr_iter})")

        # ========== 方案 3：加载数据质量 ==========
        prev_quality = self._load_prev_quality()
        if prev_quality is not None:
            logger.info(f"📊 Loaded data quality = {prev_quality:.6f}  (iter={self.curr_iter})")

        if metric_name == 'accuracy':
            higher_is_better = True
            stagnation_threshold = 0.015  # 从 0.005 提高到 0.015
        else:
            higher_is_better = False
            stagnation_threshold = 0.5

        # ========== 方案 2：加载 BestRecipeManager ==========
        best_manager = self._load_best_manager()
        prev_output_path = self._get_prev_output_path()

        # 更新最佳记录
        if prev_output_path:
            best_manager.update(prev_output_path, prev_metric, prev_quality or 0.0, self.curr_iter - 1)

        # 检查是否需要回退
        if best_manager.should_rollback(prev_metric):
            best_recipe_path = best_manager.get_best_recipe_path()
            import shutil
            shutil.copy(best_recipe_path, output_path)
            logger.info(f"✅ Rolled back to best recipe → {output_path}")
            self._save_best_manager(best_manager)
            return output_path

        # ========== 方案 1 + 3：使用改进的 MetricController ==========
        controller = self._load_controller()
        factor = controller.compute_factor(
            prev_metric,
            prev_quality,  # 传入数据质量
            metric_name=metric_name,
            higher_is_better=higher_is_better,
            stagnation_threshold=stagnation_threshold,
        )
        self._save_controller(controller)
        self._save_best_manager(best_manager)

        # ── 关键：base 是上一轮自己的输出，在前一轮基础上累积调整 ──────────
        import yaml, os
        if prev_output_path and os.path.exists(prev_output_path):
            logger.info(f"📂 Loading base recipe from previous iter: {prev_output_path}")
            with open(prev_output_path, "r") as f:
                base_cfg = yaml.safe_load(f)
            original_types = self._extract_param_types(base_cfg)
        else:
            logger.warning(f"⚠️ Previous output not found: {prev_output_path}, using current dj_cfg")
            from jsonargparse import namespace_to_dict
            base_cfg = namespace_to_dict(self.dj_cfg) \
                if not isinstance(self.dj_cfg, dict) else deepcopy(self.dj_cfg)
            original_types = self._extract_param_types(base_cfg)

        refined_cfg = self._adjust_recipe(base_cfg, factor, original_types)

        for op in refined_cfg.get("process", []):
            op_name = next(iter(op), None)
            params = op.get(op_name) or {}
            if params:
                logger.debug(f"  [{op_name}]: {params}")

        self._save_yaml(refined_cfg, output_path)
        logger.info(f"💾 Saved refined recipe → {output_path}  (factor={factor:.3f})")
        return output_path

    @staticmethod
    def _extract_param_types(cfg: dict) -> dict:
        """从 YAML dict 提取每个参数的原始类型，用于调整后类型还原。"""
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

        def adjust_numeric(v, scale=0.02):  # 从 0.05 降低到 0.02
            delta = v * scale
            return v + delta if factor > 1 else v - delta

        def adjust_ratio(v):
            delta = 0.02  # 从 0.05 降低到 0.02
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

                    if "ratio" in k:
                        new_v = adjust_ratio(v)
                    elif "threshold" in k:
                        new_v = adjust_numeric(v, scale=0.1)
                        if "jaccard" in k:
                            new_v = max(0.0, min(1.0, new_v))
                    else:
                        new_v = adjust_numeric(v, scale=0.05)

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

    def _get_output_path(self) -> str:
        import os
        base = self.extra_cfg.path_model_feedback_recipe
        return os.path.join(os.path.dirname(base), f"iter_{self.curr_iter}", os.path.basename(base))

    def _get_prev_output_path(self):
        import os
        if self.curr_iter <= 1:
            return None
        base = self.extra_cfg.path_model_feedback_recipe
        return os.path.join(os.path.dirname(base), f"iter_{self.curr_iter - 1}", os.path.basename(base))

    def _load_controller(self):
        import os, json
        path = "/mnt/lhb/outputs/outputs1_new/demo-sandbox/controller_state.json"
        if not os.path.exists(path):
            return MetricController()
        try:
            with open(path) as f:
                return MetricController(json.load(f))
        except Exception:
            return MetricController()

    def _save_controller(self, ctrl):
        import json, os
        path = "/mnt/lhb/outputs/outputs1_new/demo-sandbox/controller_state.json"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(ctrl.to_dict(), f, indent=2)

    def _load_prev_metric(self):
        import os, json
        if self.curr_iter <= 1:
            return None
        path = f"/mnt/lhb/outputs/outputs1_new/demo-sandbox/iter_{self.curr_iter - 1}/eval_results.json"
        if not os.path.exists(path):
            return None
        with open(path) as f:
            payload = json.load(f)

        metric_name = payload.get('metric_name')
        metric_value = payload.get('metric_value')

        if metric_name is not None and metric_value is not None:
            return str(metric_name), float(metric_value)

        # backward compatibility
        if payload.get('accuracy') is not None:
            return 'accuracy', float(payload.get('accuracy'))
        if payload.get('perplexity') is not None:
            return 'perplexity', float(payload.get('perplexity'))
        return None

    def _load_prev_quality(self):
        """加载上一轮的数据质量（从 context_infos 中的 eval_data）"""
        import os, json
        if self.curr_iter <= 1:
            return None

        # 尝试从 context_infos.json 中加载
        context_path = os.path.join(self.work_dir, "context_infos.json")
        if not os.path.exists(context_path):
            return None

        try:
            with open(context_path) as f:
                global_infos = json.load(f)

            # 找到上一轮的 context_infos
            if len(global_infos) < self.curr_iter:
                return None

            prev_context = global_infos[self.curr_iter - 2]  # 索引从 0 开始

            # 查找 eval_data 的输出
            for pipeline_info in prev_context.get('pipeline_infos', []):
                for job_info in pipeline_info.get('job_infos', []):
                    if job_info.get('meta_name') == 'eval_data':
                        outputs = job_info.get('outputs', [])
                        if outputs and len(outputs) > 0:
                            quality = outputs[0]
                            return float(quality)

            return None
        except Exception as e:
            logger.warning(f"Failed to load prev quality: {e}")
            return None

    def _load_best_manager(self):
        """加载 BestRecipeManager"""
        import os
        path = os.path.join(self.work_dir, "best_recipe_state.json")
        return BestRecipeManager.load_state(self.work_dir, path)

    def _save_best_manager(self, manager):
        """保存 BestRecipeManager"""
        import os
        path = os.path.join(self.work_dir, "best_recipe_state.json")
        manager.save_state(path)

    def _save_yaml(self, cfg, path):
        import yaml, os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    def _fallback_recipe(self, output_path: str) -> str:
        from jsonargparse import namespace_to_dict
        import yaml

        # 修复：如果 dj_cfg 是 None 或引用字符串，需要先初始化
        if self.dj_cfg is None or (isinstance(self.dj_cfg, str) and self.dj_cfg.startswith('-')):
            logger.warning(f"⚠️ dj_cfg is {self.dj_cfg} in _fallback_recipe, attempting to load from job_cfg...")

            # 尝试从 job_cfg 中获取原始的 dj_configs 配置（非 input 块内的）
            original_dj_cfg = self.job_cfg.get(JobRequiredKeys.dj_configs.value, None)

            if original_dj_cfg and isinstance(original_dj_cfg, str) and not original_dj_cfg.startswith('-'):
                # 如果是配置文件路径，直接加载 YAML 文件
                logger.info(f"📂 Loading dj_cfg from: {original_dj_cfg}")
                with open(original_dj_cfg, 'r') as f:
                    self.dj_cfg = yaml.safe_load(f)
            else:
                # 尝试调用 specify_dj_and_extra_configs
                self.specify_dj_and_extra_configs(allow_fail=False)

        if self.dj_cfg is None:
            raise ValueError("Cannot create fallback recipe: dj_cfg is still None after initialization")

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
        if not export_path:
            return None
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

        if isinstance(self.inited_dj_cfg, dict):
            export_path = self.inited_dj_cfg.get('export_path')
        else:
            export_path = getattr(self.inited_dj_cfg, 'export_path', None)

        try:
            size = os.path.getsize(export_path)
            logger.info(f"📦 Dataset size: {size} bytes at {export_path}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to get dataset size: {e}")

        line_count = self._count_lines(export_path)
        if line_count == 0:
            logger.warning(
                f"⚠️ Processed dataset is empty at: {export_path}. "
                f"Attempting fallback to previous iter data."
            )
            prev_path = self._find_prev_export_path(export_path)
            if prev_path and os.path.exists(prev_path) and self._count_lines(prev_path) > 0:
                os.makedirs(os.path.dirname(export_path), exist_ok=True)
                shutil.copy2(prev_path, export_path)
                logger.warning(f"⚠️ Fallback: copied [{prev_path}] → [{export_path}]")
            else:
                raise RuntimeError(
                    f"Processed dataset is empty at [{export_path}] and no valid fallback found."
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
    """
    用清洗后的数据训练/微调模型。

    extra_cfg（来自 qwen_extra_train_config.json）关键字段：
      - type         : 训练器类型，对应 factories.py 注册名（如 'qwen2_text_train'）
      - model_path   : 本地模型路径
      - train_dataset: 训练数据路径（由 sandbox input 机制注入）
      - output_dir   : 模型输出基础目录（自动追加 iter_N 子目录）
    """

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(TrainModelHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        import os

        # ── 将 output_dir 按迭代子目录隔离，避免各轮覆盖 ──────────────
        base_output_dir = self._get_cfg_field(
            'output_dir', '/mnt/lhb/outputs/outputs1_new/demo-sandbox/trained_model')
        iter_output_dir = os.path.join(
            base_output_dir.rstrip('/'), f"iter_{self.curr_iter}")
        self._set_cfg_field('output_dir', iter_output_dir)
        logger.info(f"🗂️  Training output dir: {iter_output_dir}")

        # ========== 新增：检查是否有未完成的 checkpoint ==========
        checkpoint_dir = os.path.join(iter_output_dir, "checkpoint")
        if os.path.exists(checkpoint_dir) and len(os.listdir(checkpoint_dir)) > 0:
            logger.info(f"🔄 Found existing checkpoint in {checkpoint_dir}. Resume training!")
            self._set_cfg_field('resume_from_checkpoint', checkpoint_dir)
        else:
            logger.info(f"🆕 No checkpoint found. Starting fresh training.")

        train_dataset = self._get_cfg_field('train_dataset')
        logger.info(f"📚 Training dataset  : {train_dataset}")
        logger.info(f"🔍 extra_cfg type: {type(self.extra_cfg)}")
        logger.info(f"🔍 extra_cfg content: {self.extra_cfg}")
        logger.info(f"🚀 Starting model training (iter={self.curr_iter}) ...")

        model_trainer = model_train_executor_factory(self.extra_cfg, watcher=self.watcher)

        if model_trainer is None:
            raise RuntimeError(
                "model_train_executor_factory returned None. "
                "Check that 'type' in qwen_extra_train_config.json "
                "matches a registered trainer name in factories.py."
            )

        # ── 获取 type，兼容扁平结构和嵌套 model_config 结构 ────────────
        # 扁平结构（与 qwen_local_eval_config.yaml 一致）：
        #   extra_cfg.type = 'qwen2_text_train'
        #   → model_trainer.model_config 可能为 None
        # 嵌套结构：
        #   extra_cfg.model_config.type = 'qwen2_text_train'
        #   → model_trainer.model_config['type'] 正常
        model_type = None
        if model_trainer.model_config is not None:
            try:
                model_type = model_trainer.model_config['type']
            except (KeyError, TypeError):
                pass

        if model_type is None:
            model_type = self._get_cfg_field('type')

        if model_type is None:
            raise RuntimeError(
                "Cannot determine model type. "
                "Set 'type' in qwen_extra_train_config.json."
            )

        logger.info(f"🔧 Model type: {model_type}")
        ret = asyncio.run(model_trainer.run(model_type, **kwargs))

        trained_model_path = self._resolve_model_path(ret, iter_output_dir)
        logger.info(f"✅ Training complete. Model at: {trained_model_path}")
        return trained_model_path

    def _get_cfg_field(self, field: str, default=None):
        """从 extra_cfg（dict 或 Namespace）安全读取字段。"""
        if self.extra_cfg is None:
            return default
        if isinstance(self.extra_cfg, dict):
            return self.extra_cfg.get(field, default)
        return getattr(self.extra_cfg, field, default)

    def _set_cfg_field(self, field: str, value):
        """向 extra_cfg（dict 或 Namespace）安全写入字段。"""
        if self.extra_cfg is None:
            return
        if isinstance(self.extra_cfg, dict):
            self.extra_cfg[field] = value
        else:
            try:
                setattr(self.extra_cfg, field, value)
            except Exception as e:
                logger.warning(f"⚠️ Cannot set extra_cfg.{field}: {e}")

    @staticmethod
    def _resolve_model_path(ret, fallback_dir: str) -> str:
        """
        从训练器返回值提取模型路径，兼容多种格式：
          str / Path → 直接使用（存在才用，否则退化）
          dict       → 依次尝试 output_dir / model_path / checkpoint_dir / save_dir
          None       → 退化到 fallback_dir
        """
        import os
        if ret is None:
            return fallback_dir
        if isinstance(ret, str):
            return ret if os.path.exists(ret) else fallback_dir
        if hasattr(ret, '__fspath__'):
            return str(ret)
        if isinstance(ret, dict):
            for key in ('output_dir', 'model_path', 'checkpoint_dir', 'save_dir'):
                if ret.get(key):
                    return str(ret[key])
        return fallback_dir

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
    运行模型评估，解析 metric（优先 accuracy，其次 perplexity），写入
    ./outputs/demo-sandbox/iter_{N}/eval_results.json
    供下一轮 RefineRecipeViaModelFeedbackHook 读取。

    当 sandbox.yaml 中配置了 TrainModelHook 时，
    extra_configs.model_path 会被注入本轮训练后的模型路径，
    评估的是本轮新训练的模型而非固定 checkpoint。
    """

    def __init__(self, job_cfg, watcher, *args, **kwargs):
        super(EvaluateModelHook, self).__init__(job_cfg, watcher, *args, **kwargs)

    def hook(self, **kwargs):
        import json, os

        # 记录本轮评估使用的模型路径（来自 input 注入）
        model_path = None
        if self.extra_cfg:
            if isinstance(self.extra_cfg, dict):
                model_path = self.extra_cfg.get('model_path')
            else:
                model_path = getattr(self.extra_cfg, 'model_path', None)
        if model_path:
            logger.info(f"🔍 Evaluating model at: {model_path}")
        else:
            logger.info("🔍 Evaluating with model_path from eval config (no trained_model_path injected)")

        model_evaluator = model_evaluator_factory(self.extra_cfg)
        eval_res        = model_evaluator.run(kwargs)

        self.watcher.watch(eval_res, self.meta_name)

        metric_name, metric_value = self._parse_metric(eval_res)
        if metric_value is None:
            raise ValueError(f"Metric is None! eval_res={eval_res}")
        metric_value = float(metric_value)

        result_file = f"/mnt/lhb/outputs/outputs1_new/demo-sandbox/iter_{self.curr_iter}/eval_results.json"
        os.makedirs(os.path.dirname(result_file), exist_ok=True)
        with open(result_file, "w") as f:
            json.dump({
                "metric_name": metric_name,
                "metric_value": metric_value,
                "accuracy": metric_value if metric_name == 'accuracy' else None,
                "perplexity": metric_value if metric_name == 'perplexity' else None,
                "model_path": model_path,
                "raw": str(eval_res),
            }, f, indent=2)

        logger.info(f"✅  Saved {metric_name}={metric_value:.6f} → {result_file}")
        return metric_value

    @staticmethod
    def _parse_metric(eval_res) -> tuple[str, float | None]:
        if isinstance(eval_res, (int, float)):
            return 'perplexity', eval_res
        if isinstance(eval_res, tuple):
            if len(eval_res) > 1 and isinstance(eval_res[1], dict):
                nested = eval_res[1]
                if nested.get('accuracy') is not None:
                    return 'accuracy', nested.get('accuracy')
                if nested.get('perplexity') is not None:
                    return 'perplexity', nested.get('perplexity')
                if nested.get('metrics', {}).get('accuracy') is not None:
                    return 'accuracy', nested.get('metrics', {}).get('accuracy')
                if nested.get('metrics', {}).get('perplexity') is not None:
                    return 'perplexity', nested.get('metrics', {}).get('perplexity')
            return 'perplexity', eval_res[0]
        if isinstance(eval_res, dict):
            if eval_res.get("accuracy") is not None:
                return 'accuracy', eval_res.get("accuracy")
            if eval_res.get("metrics", {}).get("accuracy") is not None:
                return 'accuracy', eval_res.get("metrics", {}).get("accuracy")
            if eval_res.get("perplexity") is not None:
                return 'perplexity', eval_res.get("perplexity")
            if eval_res.get("metrics", {}).get("perplexity") is not None:
                return 'perplexity', eval_res.get("metrics", {}).get("perplexity")
        return 'perplexity', None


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


def register_hook(job_cfg, watcher, pipeline_name=None, work_dir=None):
    if job_cfg.hook not in HOOK_MAPPING:
        raise ValueError(f'Undefined hook: [{job_cfg.hook}].')
    return HOOK_MAPPING[job_cfg.hook](job_cfg, watcher, pipeline_name=pipeline_name, work_dir=work_dir)
