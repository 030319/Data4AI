import os
import yaml
from loguru import logger

FILTER_PARAM_DIRECTIONS = {
    'text_length_filter.min_len':            True,
    'text_length_filter.max_len':            False,
    'words_num_filter.min_num':              True,
    'words_num_filter.max_num':              False,
    'alphanumeric_filter.min_ratio':         True,
    'alphanumeric_filter.max_ratio':         False,
    'special_characters_filter.max_ratio':   False,
    'stopwords_filter.min_ratio':            True,
    'language_id_score_filter.min_score':    True,
    'word_repetition_filter.max_ratio':      False,
    'character_repetition_filter.max_ratio': False,
}

PARAM_BOUNDS = {
    'text_length_filter.min_len':            (0, 10000),
    'text_length_filter.max_len':            (500, 500000),
    'words_num_filter.min_num':              (0, 500),
    'words_num_filter.max_num':              (100, 100000),
    'alphanumeric_filter.min_ratio':         (0.0, 0.99),
    'alphanumeric_filter.max_ratio':         (0.01, 1.0),
    'special_characters_filter.max_ratio':   (0.01, 0.99),
    'stopwords_filter.min_ratio':            (0.0, 0.5),
    'language_id_score_filter.min_score':    (0.0, 0.99),
    'word_repetition_filter.max_ratio':      (0.05, 0.99),
    'character_repetition_filter.max_ratio': (0.05, 0.99),
}

def _find_op_param(process_list, op_name, param_name):
    for i, op_dict in enumerate(process_list):
        if not isinstance(op_dict, dict):
            continue
        if op_name in op_dict:
            op_cfg = op_dict[op_name]
            if isinstance(op_cfg, dict) and param_name in op_cfg:
                return i, op_cfg[param_name]
    return None, None

def _set_op_param(process_list, op_name, param_name, new_value):
    for op_dict in process_list:
        if not isinstance(op_dict, dict):
            continue
        if op_name in op_dict:
            if op_dict[op_name] is None:
                op_dict[op_name] = {}
            op_dict[op_name][param_name] = new_value
            return True
    return False

def modify_recipe_via_model_feedback(
    base_recipe_path, eval_result, output_recipe_path,
    target_perplexity=100.0, perplexity_threshold=0.15,
    adjust_step=0.05, params_to_adjust=None,
):
    if isinstance(eval_result, dict):
        perplexity = eval_result.get('perplexity', None)
    else:
        perplexity = getattr(eval_result, 'perplexity', None)

    if perplexity is None:
        logger.warning('Cannot find perplexity in eval_result, skip.')
        return base_recipe_path

    logger.info(f'Model feedback: perplexity={perplexity:.4f}, target={target_perplexity}')

    upper = target_perplexity * (1 + perplexity_threshold)
    lower = target_perplexity * (1 - perplexity_threshold)

    if perplexity > upper:
        direction = 'tighten'
        logger.info(f'PPL {perplexity:.2f} > {upper:.2f} → 收紧过滤器')
    elif perplexity < lower:
        direction = 'relax'
        logger.info(f'PPL {perplexity:.2f} < {lower:.2f} → 放宽过滤器')
    else:
        direction = 'none'
        logger.info(f'PPL {perplexity:.2f} 在目标范围内，无需调整')

    with open(base_recipe_path, 'r', encoding='utf-8') as f:
        recipe = yaml.safe_load(f)

    os.makedirs(os.path.dirname(os.path.abspath(output_recipe_path)), exist_ok=True)

    if direction == 'none':
        with open(output_recipe_path, 'w', encoding='utf-8') as f:
            yaml.dump(recipe, f, allow_unicode=True, default_flow_style=False)
        logger.info(f'No adjustment. Recipe copied to: {output_recipe_path}')
        return output_recipe_path

    process_list = recipe.get('process', [])
    active_params = params_to_adjust or list(FILTER_PARAM_DIRECTIONS.keys())
    adjusted_count = 0

    for param_key in active_params:
        if param_key not in FILTER_PARAM_DIRECTIONS:
            continue
        op_name, param_name = param_key.split('.', 1)
        _, current_value = _find_op_param(process_list, op_name, param_name)
        if current_value is None:
            continue
        try:
            current_value = float(current_value)
        except (TypeError, ValueError):
            continue
        if current_value < 0:
            current_value = 0.0

        strict_when_large = FILTER_PARAM_DIRECTIONS[param_key]
        delta = max(abs(current_value) * adjust_step, 1e-4)

        if direction == 'tighten':
            new_value = current_value + delta if strict_when_large else current_value - delta
        else:
            new_value = current_value - delta if strict_when_large else current_value + delta

        if param_key in PARAM_BOUNDS:
            low, high = PARAM_BOUNDS[param_key]
            new_value = max(low, min(high, new_value))

        if param_name in ('min_len', 'max_len', 'min_num', 'max_num'):
            new_value = round(new_value)

        _set_op_param(process_list, op_name, param_name, new_value)
        logger.info(f'  [{direction}] {param_key}: {current_value:.4f} → {new_value:.4f}')
        adjusted_count += 1

    logger.info(f'Adjusted {adjusted_count} parameters.')

    with open(output_recipe_path, 'w', encoding='utf-8') as f:
        yaml.dump(recipe, f, allow_unicode=True, default_flow_style=False)

    logger.info(f'✅ Refined recipe saved to: {output_recipe_path}')
    return output_recipe_path
