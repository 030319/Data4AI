#!/usr/bin/env python
"""
测试续跑功能的脚本

使用方法：
1. 首次运行：python test_resume_feature.py
2. 中断后续跑：python test_resume_feature.py --resume
"""

import json
import os
import sys
from pathlib import Path

def check_context_infos(work_dir):
    """检查 context_infos.json 文件内容"""
    context_path = os.path.join(work_dir, "context_infos.json")

    if not os.path.exists(context_path):
        print(f"❌ context_infos.json 不存在: {context_path}")
        return

    print(f"\n📄 检查 context_infos.json:")
    print(f"   路径: {context_path}")

    with open(context_path, 'r') as f:
        data = json.load(f)

    print(f"   总迭代数: {len(data)}")

    for iter_data in data:
        iter_num = iter_data.get('iter', '?')
        print(f"\n   ━━━ 迭代 {iter_num} ━━━")

        for pipeline_info in iter_data.get('pipeline_infos', []):
            pipeline_name = pipeline_info.get('pipeline_name', 'unknown')
            print(f"   📦 Pipeline: {pipeline_name}")

            for job_info in pipeline_info.get('job_infos', []):
                meta_name = job_info.get('meta_name', 'unknown')
                status = job_info.get('status', 'unknown')
                start_time = job_info.get('start_time', 'N/A')
                end_time = job_info.get('end_time', 'N/A')
                error_msg = job_info.get('error_msg', None)

                status_icon = {
                    'completed': '✅',
                    'running': '🔄',
                    'failed': '❌',
                    'pending': '⏳'
                }.get(status, '❓')

                print(f"      {status_icon} Job: {meta_name}")
                print(f"         状态: {status}")
                if start_time != 'N/A':
                    print(f"         开始: {start_time}")
                if end_time != 'N/A':
                    print(f"         结束: {end_time}")
                if error_msg:
                    print(f"         错误: {error_msg}")

def print_usage():
    """打印使用说明"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║              续跑功能测试与验证                              ║
╚══════════════════════════════════════════════════════════════╝

功能说明：
  本项目已实现 Job 级别的续跑功能，支持从任意中断点恢复执行。

核心特性：
  ✅ Job 状态追踪（pending/running/completed/failed）
  ✅ 自动跳过已完成的 job
  ✅ 失败 job 自动重试
  ✅ 实时保存执行状态
  ✅ 模型训练 checkpoint 支持

使用方法：

1. 首次运行：
   python -m data_juicer_sandbox.cli.sandbox_starter \\
       --config configs/demo/sandbox.yaml

2. 中断后续跑：
   python -m data_juicer_sandbox.cli.sandbox_starter \\
       --config configs/demo/sandbox.yaml \\
       --resume

3. 查看状态：
   python test_resume_feature.py --check <work_dir>

测试场景：

场景 1 - 中途中断恢复：
  1. 运行一个包含多个 job 的 pipeline
  2. 在某个 job 完成后手动中断（Ctrl+C）
  3. 使用 --resume 重新运行
  4. 预期：跳过已完成的 job，从中断处继续

场景 2 - 失败重试：
  1. 运行 pipeline，让某个 job 故意失败
  2. 修复问题后使用 --resume 重新运行
  3. 预期：跳过已完成的 job，重新执行失败的 job

场景 3 - 多轮迭代续跑：
  1. 配置 max_iter_num: 3
  2. 在第 2 轮的中间中断
  3. 使用 --resume 重新运行
  4. 预期：第 1 轮完全跳过，第 2 轮从中断处继续

验证命令：

# 查看状态文件（需要安装 jq）
cat <work_dir>/context_infos.json | jq '.[] | .pipeline_infos[] | .job_infos[] | {meta_name, status}'

# 查看某一轮的详细信息
cat <work_dir>/context_infos.json | jq '.[0]'

# 统计各状态的 job 数量
cat <work_dir>/context_infos.json | jq '[.[] | .pipeline_infos[] | .job_infos[] | .status] | group_by(.) | map({status: .[0], count: length})'

""")

def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == '--check' and len(sys.argv) > 2:
            work_dir = sys.argv[2]
            check_context_infos(work_dir)
        elif sys.argv[1] in ['-h', '--help']:
            print_usage()
        else:
            print(f"未知参数: {sys.argv[1]}")
            print("使用 --help 查看帮助")
    else:
        print_usage()

if __name__ == '__main__':
    main()
