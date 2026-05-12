import os  
import argparse  
import numpy as np  
from openai import OpenAI  
from tqdm import tqdm  
from time import sleep  
from utils import choices, format_example, gen_prompt, run_eval  
from concurrent.futures import ThreadPoolExecutor, as_completed  
# 设置环境变量，防止内网请求走代理导致连接失败
os.environ['no_proxy'] = "localhost,127.0.0.1,10.66.3.5"
os.environ['NO_PROXY'] = "localhost,127.0.0.1,10.66.3.5"
  
def get_response_batch(prompts, max_workers=2):  
    """批量并发调用API，带进度条"""  
    # 这里的 base_url 对应你刚才启动 vLLM 时的 --port 8000
    client = OpenAI(  
        base_url="http://localhost:8000/v1",  
        api_key="EMPTY",  # vLLM 不需要实际的 API Key
        default_headers={"X-Failover-Enabled": "true"},  
    )  
      
    def call_api(prompt):  
        response = client.chat.completions.create(  
            messages=[  
                {"role": "system", "content": "You are a helpful and harmless assistant. You should think step-by-step."},  
                {"role": "user", "content": prompt}  
            ],  
            model="my_test_model",  
            # max_tokens=25000,  # 添加这行限制生成长度  
            # temperature=0.0  # 添加这行确保确定性输出  
        )  
        return response.choices[0].message.content  
      
    results = []  
    with ThreadPoolExecutor(max_workers=max_workers) as executor:  
        future_to_idx = {executor.submit(call_api, prompt): idx for idx, prompt in enumerate(prompts)}  
          
        # 添加进度条显示批量处理进度  
        for future in tqdm(as_completed(future_to_idx), total=len(prompts), desc="Processing batch"):  
            results.append((future_to_idx[future], future.result()))  
      
    # 按原始顺序排序  
    results.sort(key=lambda x: x[0])  
    return [r[1] for r in results]  
  
def eval(subject, dev_df, test_df, num_few_shot, max_length, cot, **kwargs):  
    cors = []  
    all_preds = []  
      
    # 预先生成所有prompts，添加进度条  
    prompts = []  
    labels = []  
    print(f"Preparing prompts for {subject}...")  
    for i in tqdm(range(test_df.shape[0]), desc="Generating prompts"):  
        prompt_end = format_example(test_df, i, subject, include_answer=False, cot=cot)  
        prompt = gen_prompt(dev_df, subject, prompt_end, num_few_shot, None, max_length, cot=cot)  
        prompts.append(prompt)  
        labels.append(test_df.iloc[i, test_df.shape[1] - 1])  
      
    # 批量并发调用（内部已有进度条）  
    print(f"Calling API for {len(prompts)} questions...")  
    preds = get_response_batch(prompts, max_workers=2)  
      
    for pred, label in zip(preds, labels):  
        if pred and pred[0] in choices:  
            cors.append(pred[0] == label)  
        all_preds.append(pred.replace("\n", "") if pred is not None else "")  
      
    acc = np.mean(cors)  
    print(f"Average accuracy {acc:.3f} - {subject}")  
    print(f"{len(cors)} results, {len(all_preds)-len(cors)} inappropriate formated answers.")  
    return all_preds  
  
if __name__ == "__main__":  
    parser = argparse.ArgumentParser()  
    parser.add_argument("--data_dir", "-d", type=str, default="../data")  
    parser.add_argument("--save_dir", "-s", type=str, default="../results/GPT4")  
    parser.add_argument("--num_few_shot", "-n", type=int, default=0)  
    parser.add_argument("--max_length", type=int, default=4096)  
    parser.add_argument("--cot", action='store_true')  
    args = parser.parse_args()  
    print('\n\n\n=========================')  
    print(f'args = {args}')  
    print('=========================')  
  
    run_eval(None, None, eval, args)