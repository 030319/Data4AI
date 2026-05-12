#!/usr/bin/env python
"""
续跑功能演示示例

这个脚本模拟一个简单的 pipeline 执行过程，展示续跑功能的工作原理。
"""

import json
import os
import sys
import time
from datetime import datetime

# 模拟的工作目录
DEMO_WORK_DIR = "/tmp/resume_demo"

def simulate_job(job_name, duration=2, should_fail=False):
    """模拟一个 job 的执行"""
    print(f"  🔄 执行 Job: {job_name}")
    print(f"     开始时间: {datetime.now().strftime('%H:%M:%S')}")

    for i in range(duration):
        time.sleep(1)
        print(f"     进度: {i+1}/{duration}")

    if should_fail:
        print(f"  ❌ Job {job_name} 失败!")
        raise Exception(f"Job {job_name} 模拟失败")

    print(f"  ✅ Job {job_name} 完成!")
    print(f"     结束时间: {datetime.now().strftime('%H:%M:%S')}")
    return f"output_of_{job_name}"

def load_context_infos(work_dir):
    """加载已有的 context_infos"""
    context_path = os.path.join(work_dir, "context_infos.json")
    if os.path.exists(context_path):
        with open(context_path, 'r') as f:
            return json.load(f)
    return []

def save_context_infos(work_dir, context_infos):
    """保存 context_infos"""
    os.makedirs(work_dir, exist_ok=True)
    context_path = os.path.join(work_dir, "context_infos.json")
    with open(context_path, 'w') as f:
        json.dump(context_infos, f, indent=2)

def get_job_status(context_infos, iter_num, pipeline_name, job_name):
    """获取 job 的状态"""
    for iter_data in context_infos:
        if iter_data['iter'] == iter_num:
            for pipeline_info in iter_data['pipeline_infos']:
                if pipeline_info['pipeline_name'] == pipeline_name:
                    for job_info in pipeline_info['job_infos']:
                        if job_info['meta_name'] == job_name:
                            return job_info.get('status', 'pending')
    return 'pending'

def update_job_status(context_infos, iter_num, pipeline_name, job_name, status, error_msg=None):
    """更新 job 的状态"""
    # 查找或创建 iter
    iter_data = None
    for data in context_infos:
        if data['iter'] == iter_num:
            iter_data = data
            break

    if iter_data is None:
        iter_data = {'iter': iter_num, 'pipeline_infos': []}
        context_infos.append(iter_data)

    # 查找或创建 pipeline
    pipeline_info = None
    for info in iter_data['pipeline_infos']:
        if info['pipeline_name'] == pipeline_name:
            pipeline_info = info
            break

    if pipeline_info is None:
        pipeline_info = {'pipeline_name': pipeline_name, 'job_infos': []}
        iter_data['pipeline_infos'].append(pipeline_info)

    # 查找或创建 job
    job_info = None
    for info in pipeline_info['job_infos']:
        if info['meta_name'] == job_name:
            job_info = info
            break

    if job_info is None:
        job_info = {'meta_name': job_name}
        pipeline_info['job_infos'].append(job_info)

    # 更新状态
    job_info['status'] = status
    if status == 'running':
        job_info['start_time'] = datetime.now().isoformat()
    elif status in ['completed', 'failed']:
        job_info['end_time'] = datetime.now().isoformat()
    if error_msg:
        job_info['error_msg'] = error_msg

def run_pipeline(resume=False):
    """运行演示 pipeline"""
    print("\n" + "="*60)
    print("  续跑功能演示")
    print("="*60)

    work_dir = DEMO_WORK_DIR
    pipeline_name = "demo_pipeline"
    iter_num = 1

    # 定义 jobs
    jobs = [
        ("数据分析", 2, False),
        ("配方优化", 2, False),
        ("数据处理", 3, False),
        ("模型训练", 4, False),
        ("模型评估", 2, False),
    ]

    # 加载已有状态
    context_infos = load_context_infos(work_dir) if resume else []

    if resume and context_infos:
        print(f"\n📂 从 {work_dir} 加载状态")
        completed_count = sum(
            1 for iter_data in context_infos
            for pipeline_info in iter_data.get('pipeline_infos', [])
            for job_info in pipeline_info.get('job_infos', [])
            if job_info.get('status') == 'completed'
        )
        print(f"✅ 已完成 {completed_count} 个 job")
    else:
        print(f"\n🆕 首次运行，工作目录: {work_dir}")

    print(f"\n🚀 开始执行 Pipeline: {pipeline_name} (iter={iter_num})")
    print(f"   总共 {len(jobs)} 个 job\n")

    # 执行 jobs
    for i, (job_name, duration, should_fail) in enumerate(jobs, 1):
        print(f"\n[{i}/{len(jobs)}] Job: {job_name}")

        # 检查是否已完成
        status = get_job_status(context_infos, iter_num, pipeline_name, job_name)

        if status == 'completed':
            print(f"  ✅ Job {job_name} 已完成，跳过!")
            continue

        # 标记为运行中
        update_job_status(context_infos, iter_num, pipeline_name, job_name, 'running')
        save_context_infos(work_dir, context_infos)

        try:
            # 执行 job
            result = simulate_job(job_name, duration, should_fail)

            # 标记为完成
            update_job_status(context_infos, iter_num, pipeline_name, job_name, 'completed')
            save_context_infos(work_dir, context_infos)

        except Exception as e:
            # 标记为失败
            update_job_status(context_infos, iter_num, pipeline_name, job_name, 'failed', str(e))
            save_context_infos(work_dir, context_infos)
            print(f"\n❌ Pipeline 执行失败!")
            print(f"   失败的 job: {job_name}")
            print(f"   错误信息: {str(e)}")
            print(f"\n💡 提示: 使用 --resume 参数可以从失败处继续执行")
            return False

    print("\n" + "="*60)
    print("  ✅ Pipeline 执行完成!")
    print("="*60)
    print(f"\n📊 状态文件: {os.path.join(work_dir, 'context_infos.json')}")
    return True

def show_status():
    """显示当前状态"""
    work_dir = DEMO_WORK_DIR
    context_infos = load_context_infos(work_dir)

    if not context_infos:
        print(f"\n❌ 没有找到状态文件: {work_dir}/context_infos.json")
        return

    print("\n" + "="*60)
    print("  当前执行状态")
    print("="*60)

    for iter_data in context_infos:
        iter_num = iter_data['iter']
        print(f"\n📍 迭代 {iter_num}:")

        for pipeline_info in iter_data['pipeline_infos']:
            pipeline_name = pipeline_info['pipeline_name']
            print(f"  📦 Pipeline: {pipeline_name}")

            for job_info in pipeline_info['job_infos']:
                meta_name = job_info['meta_name']
                status = job_info.get('status', 'unknown')

                status_icon = {
                    'completed': '✅',
                    'running': '🔄',
                    'failed': '❌',
                    'pending': '⏳'
                }.get(status, '❓')

                print(f"     {status_icon} {meta_name}: {status}")

                if status == 'failed':
                    error_msg = job_info.get('error_msg', 'Unknown error')
                    print(f"        错误: {error_msg}")

def clean():
    """清理演示数据"""
    import shutil
    if os.path.exists(DEMO_WORK_DIR):
        shutil.rmtree(DEMO_WORK_DIR)
        print(f"✅ 已清理演示数据: {DEMO_WORK_DIR}")
    else:
        print(f"ℹ️  演示数据不存在: {DEMO_WORK_DIR}")

def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == '--resume':
            run_pipeline(resume=True)
        elif sys.argv[1] == '--status':
            show_status()
        elif sys.argv[1] == '--clean':
            clean()
        elif sys.argv[1] in ['-h', '--help']:
            print("""
续跑功能演示脚本

用法:
  python demo_resume.py           # 首次运行
  python demo_resume.py --resume  # 续跑
  python demo_resume.py --status  # 查看状态
  python demo_resume.py --clean   # 清理数据
  python demo_resume.py --help    # 显示帮助

演示流程:
  1. 首次运行会执行 5 个 job
  2. 可以随时按 Ctrl+C 中断
  3. 使用 --resume 参数可以从中断处继续
  4. 使用 --status 查看当前执行状态
            """)
        else:
            print(f"未知参数: {sys.argv[1]}")
            print("使用 --help 查看帮助")
    else:
        run_pipeline(resume=False)

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  执行被中断!")
        print("💡 使用 --resume 参数可以从中断处继续执行")
        print(f"   python {sys.argv[0]} --resume")
