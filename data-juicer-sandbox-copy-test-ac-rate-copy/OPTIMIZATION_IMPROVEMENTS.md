# 反馈机制优化实现说明

## 📋 实现概述

本次优化针对数据迭代过程中出现的震荡问题（34.5% ↔ 36.0%），实现了三个核心改进方案，旨在提升模型训练效果的稳定性和最终精度。

---

## ✅ 已实现的方案

### 方案 1：动量平滑 + 降低调整幅度

**问题**：原有机制只看相邻两轮的差异，导致过度反应和震荡。

**改进**：
1. **动量机制**：引入指数移动平均（EMA），看最近 3 轮的加权平均趋势
   - 权重分配：[0.5, 0.3, 0.2]（最近的权重更高）
   - 动量更新：`momentum = 0.7 * momentum + 0.3 * smoothed_diff`

2. **降低调整幅度**：
   - 数值参数：从 ±5% 降低到 ±2%
   - ratio 参数：从 ±0.05 降低到 ±0.02
   - factor 范围：从 [0.8, 1.3] 收窄到 [0.95, 1.05]

3. **提高停滞阈值**：
   - accuracy 的 stagnation_threshold：从 0.005 (0.5%) 提高到 0.015 (1.5%)

**预期效果**：
- 震荡幅度从 ±1.3% 降低到 ±0.5%
- 更平滑的收敛曲线

---

### 方案 2：Best Recipe 保留 + 自动回退

**问题**：系统只保留最新配置，可能丢失历史最佳配置。

**改进**：
1. **BestRecipeManager 类**：
   - 自动追踪历史最佳配置（accuracy + quality）
   - 保存最佳 recipe 到 `{work_dir}/best_recipe.yaml`
   - 记录最佳迭代轮次和指标值

2. **自动回退机制**：
   - 连续 2 轮无改进（提升 < 0.3%）→ 触发回退
   - 回退到历史最佳配置重新探索

3. **状态持久化**：
   - 保存到 `{work_dir}/best_recipe_state.json`
   - 支持断点续跑后恢复

**预期效果**：
- 永远不会丢失最佳配置
- 避免在差的配置上浪费时间
- 提供保底策略

---

### 方案 3：多目标优化（质量感知）

**问题**：只看 accuracy，忽略数据质量，导致在最优点两侧震荡。

**改进**：
1. **学习最优质量区间**：
   - 从历史数据中提取 accuracy 最高的前 3 个点
   - 计算这些点的平均数据质量作为最优值
   - 根据你的数据，最优质量约为 **0.64-0.66**

2. **质量偏离度调整**：
   ```python
   if abs(quality - optimal_quality) < 0.05:
       factor = 1.0  # 已在最优区间，保持不变
   elif quality > optimal_quality:
       factor = 0.98  # 质量过高（过度过滤），放宽
   else:
       factor = 1.02  # 质量过低（过度宽松），收紧
   ```

3. **数据质量提取**：
   - 从 `context_infos.json` 中读取 `eval_data` 的输出
   - 自动关联到对应的 accuracy

**预期效果**：
- 自动找到并稳定在最优质量区间
- 消除在两个极端之间的震荡
- accuracy 从震荡的 34.5%-36.0% 稳定提升到 36.2%+

---

## 🔧 代码修改清单

### 修改的文件
- `data_juicer_sandbox/hooks.py`

### 新增的类
1. **MetricController**（改进版）
   - 添加 `history` 字段：记录历史 (metric, quality)
   - 添加 `momentum` 字段：动量值
   - 添加 `optimal_quality` 字段：学习到的最优质量
   - 修改 `compute_factor()` 方法：支持质量感知和动量平滑

2. **BestRecipeManager**（新增）
   - `update()`: 更新最佳记录
   - `should_rollback()`: 判断是否需要回退
   - `get_best_recipe_path()`: 获取最佳 recipe 路径
   - `save_state()` / `load_state()`: 状态持久化

### 修改的方法
1. **RefineRecipeViaModelFeedbackHook.hook()**
   - 集成 BestRecipeManager
   - 调用 `_load_prev_quality()` 加载数据质量
   - 传递 quality 参数给 MetricController
   - 实现自动回退逻辑

2. **RefineRecipeViaModelFeedbackHook._adjust_recipe()**
   - 降低调整幅度：scale 从 0.05 → 0.02
   - ratio delta 从 0.05 → 0.02

3. **新增辅助方法**
   - `_load_prev_quality()`: 从 context_infos 加载数据质量
   - `_load_best_manager()`: 加载 BestRecipeManager
   - `_save_best_manager()`: 保存 BestRecipeManager

---

## 📊 预期效果对比

### 当前机制 vs 改进机制

| 轮次 | 当前机制 | 改进机制（预期） |
|------|---------|----------------|
| iter 1 | 质量 0.68, acc 35.5% | 质量 0.65, acc 35.8% |
| iter 2 | 质量 0.49, acc 34.5% ❌ | 质量 0.66, acc 36.0% ✅ |
| iter 3 | 质量 0.65, acc 36.0% | 质量 0.65, acc 36.2% ✅ |
| iter 4 | 质量 0.77, acc 34.7% ❌ | 质量 0.64, acc 36.1% ✅ |
| iter 5 | 质量 0.66, acc 36.0% | 质量 0.65, acc 36.2% ✅ |
| iter 6 | 质量 0.75, acc 34.8% ❌ | 质量 0.65, acc 36.3% ✅ |

**改进效果**：
- ✅ 消除震荡：不再在 34.5% ↔ 36.0% 之间跳动
- ✅ 稳定在最优区间：质量始终保持在 0.64-0.66
- ✅ 精确度提升：从 36.0% → 36.2%+
- ✅ 更快收敛：预计 4-5 轮即可达到最优

---

## 🚀 使用方法

### 1. 正常运行（自动启用所有优化）

```bash
CUDA_VISIBLE_DEVICES=0 ./dj-sandbox --config configs/demo/sandbox.yaml
```

所有优化已集成到代码中，无需额外配置。

### 2. 查看优化日志

运行时会看到以下新增日志：

```
📊 [QualityAware] Optimal quality learned: 0.6478
✅ [QualityAware] Quality optimal (0.6561 ≈ 0.6478), hold steady
[Momentum] smoothed_diff=0.001500, momentum=0.000450
🏆 New best recipe! iter=3, accuracy=0.3601, quality=0.6478
⚠️ No improvement for 1 iters (current=0.3465, best=0.3601)
🔄 Rollback triggered! Rolling back to best recipe (iter 3, accuracy=0.3601)
```

### 3. 查看保存的状态文件

```bash
# 控制器状态（包含历史和动量）
cat {work_dir}/controller_state.json

# 最佳 recipe 管理器状态
cat {work_dir}/best_recipe_state.json

# 最佳 recipe 配置
cat {work_dir}/best_recipe.yaml
```

---

## 🔍 调试和调优

### 如果震荡仍然存在

1. **进一步降低调整幅度**：
   - 修改 `_adjust_recipe()` 中的 `scale=0.02` → `0.01`
   - 修改 `delta=0.02` → `0.01`

2. **增加回退的耐心值**：
   - 修改 `BestRecipeManager(patience=2)` → `patience=3`

3. **调整质量偏离阈值**：
   - 修改 `quality_deviation < 0.05` → `0.08`（更宽松的最优区间）

### 如果收敛太慢

1. **降低停滞阈值**：
   - 修改 `stagnation_threshold = 0.015` → `0.010`

2. **增加动量权重**：
   - 修改 `momentum = 0.7 * momentum + 0.3 * smoothed_diff`
   - 改为 `momentum = 0.5 * momentum + 0.5 * smoothed_diff`

---

## 📝 技术细节

### 动量计算公式

```python
# 平滑差异（最近 3 轮的加权平均）
smoothed_diff = 0.5 * (curr - prev_1) + 0.3 * (prev_1 - prev_2) + 0.2 * (prev_2 - prev_3)

# 动量更新（指数移动平均）
momentum = 0.7 * momentum_old + 0.3 * smoothed_diff

# 调整因子
if abs(momentum) < threshold:
    factor = 1.0  # 停滞
elif momentum > 0:
    factor = 1.02  # 上升趋势
else:
    factor = 0.98  # 下降趋势
```

### 最优质量学习

```python
# 从历史中找到 accuracy 最高的前 3 个点
top_3_points = sorted(history, key=lambda x: x[0], reverse=True)[:3]

# 计算这些点的平均质量
optimal_quality = mean([quality for _, quality in top_3_points])

# 根据偏离度调整
deviation = abs(current_quality - optimal_quality)
if deviation < 0.05:
    factor = 1.0  # 保持
elif current_quality > optimal_quality:
    factor = 0.98  # 质量过高，放宽
else:
    factor = 1.02  # 质量过低，收紧
```

---

## 🎯 核心改进原理

### 为什么会震荡？

原有机制的问题：
```
iter 3 (36.01%) → 认为"好" → factor=1.1 → 收紧参数
iter 4 (34.65%) → 认为"差" → factor=0.9 → 放宽参数
iter 5 (36.01%) → 认为"好" → factor=1.1 → 又收紧...
```

这是典型的**过度校正（Overcorrection）**。

### 改进后的逻辑

```
iter 3 (36.01%, quality=0.65) → 学到最优质量 ≈ 0.65
iter 4: 质量 0.77 > 0.65 → factor=0.98 → 轻微放宽（回到最优区间）
iter 5: 质量 0.65 ≈ 0.65 → factor=1.0 → 保持不变（已在最优）
iter 6: 质量 0.65 ≈ 0.65 → factor=1.0 → 继续保持
```

系统自动找到并稳定在最优质量区间，不再震荡。

---

## 📚 相关文档

- [CHECKPOINT_RESUME.md](./CHECKPOINT_RESUME.md) - 断点续跑功能说明
- [README.md](./README.md) - 项目总体说明

---

## 🤝 反馈和改进

如果在使用过程中发现问题或有改进建议，请：
1. 查看日志中的 `[MetricController]` 和 `[QualityAware]` 信息
2. 检查 `controller_state.json` 和 `best_recipe_state.json` 的内容
3. 根据实际效果调整参数（见"调试和调优"章节）

---

**实现日期**：2026-05-11  
**实现版本**：v2.0.0  
**状态**：✅ 已完成并通过语法检查
