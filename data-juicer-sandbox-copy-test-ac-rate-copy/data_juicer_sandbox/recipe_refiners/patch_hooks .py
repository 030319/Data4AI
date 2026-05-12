"""
patch_hooks.py - 精准替换 RefineRecipeViaModelFeedbackHook.hook() 空壳
"""
import sys

try:
    import data_juicer_sandbox.hooks as _h
    hooks_path = _h.__file__
    print(f'hooks.py 路径: {hooks_path}')
except ImportError:
    print('ERROR: 无法导入 data_juicer_sandbox.hooks')
    sys.exit(1)

with open(hooks_path, 'r', encoding='utf-8') as f:
    src = f.read()

with open(hooks_path + '.bak', 'w', encoding='utf-8') as f:
    f.write(src)
print(f'✅ 已备份到: {hooks_path}.bak')

OLD_HOOK = (
    "    def hook(self, **kwargs):\n"
    "        # TODO\n"
    "        # use model-feedback-based strategy to modify the data recipe,\n"
    "        # e.g., more mapper on the \"hard\" or \"sensitive\" data, those were\n"
    "        # ranked by user-interested measurement after model inference\n"
    "        if self.sandbox_cfg.path_model_feedback_recipe is not None:\n"
    "            # modify_recipe_model_feedback(\n"
    "            #     self.sandbox_cfg,\n"
    "            #     self.watcher.query(\"measure_on_infer_res\"),\n"
    "            #     self.sandbox_cfg.path_model_feedback_recipe)\n"
    "            raise NotImplementedError('Not implemented yet.')\n"
    "        return None"
)

NEW_HOOK = (
    "    def hook(self, **kwargs):\n"
    "        from data_juicer_sandbox.recipe_refiners.model_feedback_refiner import (\n"
    "            modify_recipe_via_model_feedback,\n"
    "        )\n"
    "        base_recipe_path = self.extra_cfg.base_recipe_path\n"
    "        output_recipe_path = self.extra_cfg.output_recipe_path\n"
    "        target_perplexity = getattr(self.extra_cfg, 'target_perplexity', 100.0)\n"
    "        perplexity_threshold = getattr(self.extra_cfg, 'perplexity_threshold', 0.15)\n"
    "        adjust_step = getattr(self.extra_cfg, 'adjust_step', 0.05)\n"
    "        params_to_adjust = getattr(self.extra_cfg, 'params_to_adjust', None)\n"
    "\n"
    "        eval_result = self.watcher.query(self.meta_name)\n"
    "        if eval_result is None:\n"
    "            logger.warning(\n"
    "                f'No eval result found for meta_name [{self.meta_name}], '\n"
    "                f'skip recipe refinement, returning base recipe.'\n"
    "            )\n"
    "            return base_recipe_path\n"
    "\n"
    "        refined_path = modify_recipe_via_model_feedback(\n"
    "            base_recipe_path=base_recipe_path,\n"
    "            eval_result=eval_result,\n"
    "            output_recipe_path=output_recipe_path,\n"
    "            target_perplexity=target_perplexity,\n"
    "            perplexity_threshold=perplexity_threshold,\n"
    "            adjust_step=adjust_step,\n"
    "            params_to_adjust=params_to_adjust,\n"
    "        )\n"
    "        return refined_path"
)

if OLD_HOOK not in src:
    print('ERROR: 未找到目标代码段，请确认 hooks.py 内容正确。')
    # 调试：打印前后各50字符
    idx = src.find('NotImplementedError')
    if idx >= 0:
        print(f'找到 NotImplementedError 位置: {idx}')
        print(repr(src[idx-200:idx+100]))
    sys.exit(1)

new_src = src.replace(OLD_HOOK, NEW_HOOK, 1)

with open(hooks_path, 'w', encoding='utf-8') as f:
    f.write(new_src)

with open(hooks_path, 'r', encoding='utf-8') as f:
    verify = f.read()

if 'modify_recipe_via_model_feedback' in verify and OLD_HOOK not in verify:
    print('✅ hooks.py 修改成功！')
else:
    print('ERROR: 验证失败')
    sys.exit(1)