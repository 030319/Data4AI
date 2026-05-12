import os
import argparse
import numpy as np
import openai
from tqdm import tqdm
from time import sleep
from utils import choices, format_example, gen_prompt, run_eval
from openai import OpenAI



def get_response(inputs):
    client = OpenAI(
	base_url="http://10.0.180.12:8899/v1",
	api_key="XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX",
	default_headers={"X-Failover-Enabled":"true"},
    )

    response = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful and harmless assistant. You should think step-by-step."
            },
            {
                "role": "user",
                "content": inputs
            }
        ],
        model="Qwen3-4B-Thinking-2507",
        )
    return response.choices[0].message.content

def eval(subject, dev_df, test_df, num_few_shot, max_length, cot, **kwargs):
    cors = []
    all_preds = []

    for i in tqdm(range(test_df.shape[0])):
        prompt_end = format_example(test_df, i, subject, include_answer=False, cot=cot)
        prompt = gen_prompt(dev_df, subject, prompt_end, num_few_shot, None,max_length, cot=cot)
        label = test_df.iloc[i, test_df.shape[1] - 1]
        

        pred = get_response(prompt)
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

