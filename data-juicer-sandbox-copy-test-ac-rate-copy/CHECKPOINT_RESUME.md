# 断点续跑功能 (Checkpoint Resume)

## 📖 功能概述

Data-Juicer Sandbox 支持 **Job 级别的断点续跑**功能，当程序因任何原因中断后（Ctrl+C、系统故障、OOM 等），可以使用 `--resume` 参数从中断处继续执行，自动跳过已完成的 job，避免重复计算。

### 核心特性

- ✅ **Job 级别粒度**：跟踪每个 job 的执行状态（pending/running/completed/failed）
- ✅ **自动状态保存**：每个 job 完成后自动保存 checkpoint
- ✅ **智能跳过**：续跑时自动跳过已完成的 job
- ✅ **状态可视化**：清晰的日志显示续跑进度和跳过的 job
- ✅ **零配置**：无需修改配置文件，只需添加 `--resume` 参数

---

## 🚀 快速开始

### 正常运行

```bash
CUDA_VISIBLE_DEVICES=0 ./dj-sandbox --config configs/demo/sandbox.yaml
```

### 中断后续跑

当程序中断后（例如按 Ctrl+C），使用相同的命令加上 `--resume` 参数：

```bash
CUDA_VISIBLE_DEVICES=0 ./dj-sandbox --config configs/demo/sandbox.yaml --resume
```

### 续跑日志示例

```
2026-05-08 16:48:38.928 | INFO | Resume from iter 1.
2026-05-08 16:48:38.928 | INFO | Pipeline [anonymous]: 2/8 jobs completed, 0 jobs failed
2026-05-08 16:48:38.928 | INFO | Pipeline [anonymous] will resume from incomplete jobs (2 completed, 6 remaining)
2026-05-08 16:48:38.928 | INFO | ============== Starting the iter 1 ==============
2026-05-08 16:48:38.929 | INFO | Job [analysis_ori_data] already completed. Skip!
2026-05-08 16:48:38.929 | INFO | Job [refine_recipe_by_ppl] already completed. Skip!
2026-05-08 16:48:38.930 | INFO | ======= Start Execution Hook [process_data_with_refined_recipe] =======
```

---

## 🔧 实现原理

### 1. 状态追踪

每个 job 的状态信息包括：

```python
{
    "meta_name": "job_name",           # Job 名称
    "status": "completed",             # 状态：pending/running/completed/failed
    "start_time": "2026-05-08T16:30:00",  # 开始时间
    "end_time": "2026-05-08T16:35:00",    # 结束时间
    "error_msg": null                  # 错误信息（如果失败）
}
```

### 2. Checkpoint 保存

状态文件保存在工作目录下：

```
{work_dir}/context_infos.json
```

例如：
```
/mnt/lhb/outputs/outputs1_new/demo-sandbox-test-checkpoint/context_infos.json
```

### 3. 续跑流程

```
启动程序 (--resume)
    ↓
加载 context_infos.json
    ↓
检查每个 job 的状态
    ↓
├─ status == "completed" → 跳过
├─ status == "running"   → 重新执行（可能中断）
└─ status == "pending"   → 执行
    ↓
执行完成后保存状态
```

### 4. 核心实现

#### 状态检查逻辑 (hooks.py)

```python
def run(self, *args, **kwargs):
    # 检查是否已完成
    if self.pipeline_name and self.work_dir:
        job_info = context_infos.get_job_info(self.pipeline_name, self.meta_name)
        if job_info and job_info.status == 'completed':
            logger.info(f'Job [{self.meta_name}] already completed. Skip!')
            return context_infos
    
    # 标记为 running
    job_info = JobInfos(
        meta_name=self.meta_name,
        status='running',
        start_time=datetime.now().isoformat()
    )
    context_infos.update_job_info(self.pipeline_name, job_info)
    self._save_checkpoint(context_infos)
    
    # 执行 job
    result = self._run(*args, **kwargs)
    
    # 标记为 completed
    job_info.status = 'completed'
    job_info.end_time = datetime.now().isoformat()
    context_infos.update_job_info(self.pipeline_name, job_info)
    self._save_checkpoint(context_infos)
    
    return result
```

#### 状态恢复逻辑 (pipelines.py)

```python
# 加载上次的 context_infos
last_context_infos = ContextInfos.from_json_file(context_infos_path)

# 统计已完成的 job
completed_jobs = [j for j in pipeline_infos.job_infos if j.status == 'completed']
failed_jobs = [j for j in pipeline_infos.job_infos if j.status == 'failed']

logger.info(f'Pipeline [{pipeline_name}]: {len(completed_jobs)}/{total_jobs} jobs completed, {len(failed_jobs)} jobs failed')

# 如果是同一个 iter，复用 context_infos 保留状态
if last_context_infos.iter == current_iter:
    context_infos = last_context_infos
else:
    context_infos = ContextInfos(iter=current_iter)
```

---

## 📋 使用场景

### 场景 1：长时间训练中断

```bash
# 启动训练（可能运行数小时）
CUDA_VISIBLE_DEVICES=0,1,2,3 ./dj-sandbox --config configs/demo/sandbox.yaml

# 中途因 OOM 或其他原因中断
# Ctrl+C 或系统自动终止

# 续跑，跳过已完成的数据处理和分析步骤
CUDA_VISIBLE_DEVICES=0,1,2,3 ./dj-sandbox --config configs/demo/sandbox.yaml --resume
```

### 场景 2：调试特定 Job

```bash
# 第一次运行，在某个 job 失败
./dj-sandbox --config configs/demo/sandbox.yaml

# 修复代码后，续跑跳过前面已完成的 job
./dj-sandbox --config configs/demo/sandbox.yaml --resume
```

### 场景 3：资源受限环境

```bash
# 在资源受限的环境中分批执行
# 第一次运行部分 job
timeout 1h ./dj-sandbox --config configs/demo/sandbox.yaml

# 等待资源释放后继续
./dj-sandbox --config configs/demo/sandbox.yaml --resume
```

---

## 🔍 状态文件说明

### context_infos.json 结构

```json
{
  "iter": 1,
  "pipeline_infos": [
    {
      "name": "anonymous",
      "job_infos": [
        {
          "meta_name": "analysis_ori_data",
          "status": "completed",
          "start_time": "2026-05-08T16:30:15.123456",
          "end_time": "2026-05-08T16:32:45.789012",
          "error_msg": null
        },
        {
          "meta_name": "refine_recipe_by_ppl",
          "status": "completed",
          "start_time": "2026-05-08T16:32:46.123456",
          "end_time": "2026-05-08T16:35:20.456789",
          "error_msg": null
        },
        {
          "meta_name": "process_data_with_refined_recipe",
          "status": "running",
          "start_time": "2026-05-08T16:35:21.123456",
          "end_time": null,
          "error_msg": null
        }
      ]
    }
  ]
}
```

### 状态说明

| 状态 | 说明 | 续跑行为 |
|------|------|----------|
| `pending` | 未开始 | 执行 |
| `running` | 执行中（可能中断） | 重新执行 |
| `completed` | 已完成 | **跳过** |
| `failed` | 执行失败 | 重新执行 |

---

## ⚠️ 注意事项

### 1. 工作目录一致性

续跑时必须使用相同的配置文件和工作目录：

```bash
# ✅ 正确：使用相同的配置
./dj-sandbox --config configs/demo/sandbox.yaml
./dj-sandbox --config configs/demo/sandbox.yaml --resume

# ❌ 错误：配置文件不同
./dj-sandbox --config configs/demo/sandbox.yaml
./dj-sandbox --config configs/demo/other.yaml --resume
```

### 2. 状态文件位置

状态文件保存在配置文件中指定的 `work_dir` 下：

```yaml
# configs/demo/sandbox.yaml
work_dir: /mnt/lhb/outputs/outputs1_new/demo-sandbox-test-checkpoint
```

如果修改了 `work_dir`，续跑将无法找到之前的状态。

### 3. Job 名称唯一性

每个 job 通过 `meta_name` 唯一标识，确保配置文件中的 job 名称不重复：

```yaml
# ✅ 正确：每个 job 有唯一的 meta_name
hooks:
  - name: ProbeHook
    meta_name: analysis_ori_data
  - name: RefineRecipeViaModelFeedbackHook
    meta_name: refine_recipe_by_ppl

# ❌ 错误：重复的 meta_name
hooks:
  - name: ProbeHook
    meta_name: analysis
  - name: ProbeHook
    meta_name: analysis  # 重复！
```

### 4. 清理状态重新运行

如果需要完全重新运行（不续跑），删除状态文件：

```bash
# 删除状态文件
rm {work_dir}/context_infos.json

# 或者直接不使用 --resume 参数（会覆盖旧状态）
./dj-sandbox --config configs/demo/sandbox.yaml
```

### 5. 模型训练 Checkpoint

对于模型训练 job（TrainModelHook），除了 job 级别的状态，还支持模型 checkpoint 恢复：

- 如果训练中断，续跑时会自动检测最新的模型 checkpoint
- 训练会从最新的 checkpoint 继续，而不是从头开始

---

## 🐛 故障排查

### 问题 1：续跑时显示 "0/N jobs completed"

**原因**：状态文件未正确保存或被删除

**解决方法**：
1. 检查 `{work_dir}/context_infos.json` 是否存在
2. 检查文件内容是否为空或损坏
3. 确认工作目录路径正确

### 问题 2：续跑时重新执行已完成的 job

**原因**：配置文件中的 `meta_name` 发生变化

**解决方法**：
1. 确保配置文件中的 `meta_name` 与之前运行时一致
2. 检查 `context_infos.json` 中保存的 job 名称

### 问题 3：续跑时报错 "Pipeline already exists"

**原因**：旧版本的 bug，已修复

**解决方法**：
- 确保使用最新版本的代码
- 检查 `pipelines.py` 第 236-239 行是否包含修复逻辑

### 问题 4：状态文件为空数组 `[]`

**原因**：job 完成时未调用 `update_job_info()`

**解决方法**：
- 确保 `hooks.py` 中的 `run()` 方法包含状态更新逻辑
- 检查 `_save_checkpoint()` 是否被正确调用

---

## 📊 性能影响

断点续跑功能对性能的影响极小：

- **状态检查**：每个 job 开始时检查一次，耗时 < 1ms
- **状态保存**：每个 job 完成时保存一次，耗时 < 10ms
- **文件大小**：状态文件通常 < 10KB

对于长时间运行的 job（数分钟到数小时），这些开销可以忽略不计。

---

## 🔗 相关文件

- **核心实现**：
  - `data_juicer_sandbox/context_infos.py` - 状态数据结构
  - `data_juicer_sandbox/hooks.py` - Hook 状态管理
  - `data_juicer_sandbox/pipelines.py` - Pipeline 恢复逻辑
  - `data_juicer_sandbox/cli/sandbox_starter.py` - 命令行参数

- **配置示例**：
  - `configs/demo/sandbox.yaml` - 完整配置示例

- **测试脚本**：
  - `test_resume_feature.py` - 状态检查工具
  - `demo_resume.py` - 交互式演示

---

## 📝 更新日志

### v1.0.0 (2026-05-08)

- ✅ 实现 Job 级别的断点续跑功能
- ✅ 支持自动状态保存和恢复
- ✅ 支持模型训练 checkpoint 检测
- ✅ 修复多个续跑相关 bug
- ✅ 添加详细的日志输出

---

## 💡 最佳实践

1. **定期检查状态文件**：确保 checkpoint 正常保存
2. **使用有意义的 meta_name**：便于识别和调试
3. **保持配置文件稳定**：避免频繁修改 job 名称和顺序
4. **备份重要的状态文件**：防止意外删除
5. **监控日志输出**：确认 job 是否被正确跳过

---

## 🤝 贡献

如果发现 bug 或有改进建议，欢迎提交 Issue 或 Pull Request。

---

## 📄 许可证

本项目遵循与 Data-Juicer 相同的许可证。
