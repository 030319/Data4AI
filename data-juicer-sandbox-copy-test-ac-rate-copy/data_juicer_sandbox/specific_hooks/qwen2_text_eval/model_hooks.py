import json
import math
import os
from pathlib import Path

import torch
from loguru import logger
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer


class Qwen2TextEvaluator:
    """
    本地推理评估器：加载 Qwen2 模型，计算数据集的平均 perplexity。
    调试阶段使用，轻量、无需外部服务。
    """

    def __init__(self, eval_cfg):
        self.model_path = eval_cfg.model_path
        self.device = getattr(
            eval_cfg, "device", "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.batch_size = getattr(eval_cfg, "batch_size", 2)
        self.max_length = getattr(eval_cfg, "max_length", 512)
        self.max_new_tokens = getattr(eval_cfg, "max_new_tokens", 32)
        self.output_dir = getattr(
            eval_cfg, "output_dir", "/mnt/lhb/outputs/outputs1_new/eval_results"
        )
        self.dataset_path = getattr(eval_cfg, "dataset_path", None)

        # metric_mode:
        # - financeiq_accuracy: 使用 FinanceIQ 单选题准确率（正确题数/总题数）
        # - perplexity: 保留旧逻辑
        self.metric_mode = getattr(eval_cfg, "metric_mode", "financeiq_accuracy")

        # FinanceIQ 评测配置
        self.financeiq_data_dir = getattr(
            eval_cfg, "financeiq_data_dir", "/workspace/XuanYuan/FinanceIQ/data"
        )
        self.financeiq_num_few_shot = getattr(eval_cfg, "financeiq_num_few_shot", 0)
        self.financeiq_subjects = getattr(eval_cfg, "financeiq_subjects", None)
        self.financeiq_cot = getattr(eval_cfg, "financeiq_cot", False)
        self.choices = ["A", "B", "C", "D"]

    def _load_model(self):
        logger.info(f"Loading Qwen2 model from: {self.model_path}")
        torch_dtype = torch.float16 if "cuda" in str(self.device) else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        model.eval()
        # 从模型实际参数获取设备，避免多卡场景下设备不一致
        self.device = next(model.parameters()).device
        logger.info(f"✅ Model loaded, actual device: {self.device}")
        return model, tokenizer

    def _load_texts(self):
        if self.dataset_path is None:
            logger.warning("dataset_path not set, using dummy texts for debug")
            return ["This is a debug text for perplexity evaluation."] * 4

        texts = []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                # 兼容常见字段名: text / content / input
                text = item.get("text") or item.get("content") or item.get("input", "")
                if text:
                    texts.append(text)

        logger.info(f"Loaded {len(texts)} texts from {self.dataset_path}")
        return texts

    def _compute_perplexity(self, model, tokenizer, texts):
        total_loss = 0.0
        total_tokens = 0

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                input_ids = inputs["input_ids"]
                attention_mask = inputs["attention_mask"]
                # pad 位置设为 -100，不参与 loss 计算
                labels = input_ids.clone()
                labels[attention_mask == 0] = -100
                outputs = model(
                    input_ids=input_ids, attention_mask=attention_mask, labels=labels
                )
                loss = outputs.loss
                num_tokens = attention_mask.sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

            logger.info(
                f"  Batch {i // self.batch_size + 1}"
                f"/{math.ceil(len(texts) / self.batch_size)}"
                f": loss={loss.item():.4f}"
            )

        if total_tokens == 0:
            return float("inf")

        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        return perplexity

    def _resolve_financeiq_subjects(self):
        test_dir = Path(self.financeiq_data_dir) / "test"
        if not test_dir.exists():
            raise FileNotFoundError(f"FinanceIQ test dir not found: {test_dir}")

        all_subjects = sorted([p.stem for p in test_dir.glob("*.csv")])
        if not all_subjects:
            raise FileNotFoundError(f"No FinanceIQ test CSV found under: {test_dir}")

        if self.financeiq_subjects:
            selected = [s for s in self.financeiq_subjects if s in all_subjects]
            if not selected:
                raise ValueError(
                    "financeiq_subjects is set but none matched existing subjects. "
                    f"Configured={self.financeiq_subjects}, Existing={all_subjects}"
                )
            return selected
        return all_subjects

    @staticmethod
    def _format_example(df, idx, include_answer=True, cot=False):
        question = str(df.iloc[idx, 0])
        prompt = f"题目：{question}"
        k = df.shape[1] - 2
        for j, option in enumerate(["A", "B", "C", "D"][:k]):
            prompt += f"\n{option}. {df.iloc[idx, j + 1]}"

        if cot:
            prompt += "\n逐步分析并给出答案选项。"
        else:
            prompt += "\n答案是："

        if include_answer:
            answer = str(df.iloc[idx, k + 1]).strip()
            prompt += f"{answer}\n\n"
        return prompt

    def _build_prompt(self, subject, dev_df, test_df, idx, cot=False):
        system_prefix = (
            "You are a helpful and harmless assistant. "
            "You should think step-by-step.\n\n"
        )
        if cot:
            prompt = (
                system_prefix
                + f"以下是关于{subject}的单项选择题，请分析并选出正确答案。\n\n"
            )
        else:
            prompt = (
                system_prefix
                + f"以下是关于{subject}的单项选择题，请直接给出正确答案的选项。\n\n"
            )

        few_shot = min(max(0, int(self.financeiq_num_few_shot)), len(dev_df))
        for i in range(few_shot):
            prompt += self._format_example(dev_df, i, include_answer=True, cot=cot)

        prompt += self._format_example(test_df, idx, include_answer=False, cot=cot)
        return prompt

    def _generate_batch(self, model, tokenizer, prompts):
        if not prompts:
            return []

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        responses = []
        for i, output_ids in enumerate(outputs):
            gen_ids = output_ids[input_lengths[i] :]
            responses.append(
                tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            )
        return responses

    def _run_financeiq_accuracy_eval(self, model, tokenizer):
        subjects = self._resolve_financeiq_subjects()

        total = 0
        correct = 0
        valid_total = 0
        subject_acc = {}
        subject_details = {}

        for subject in subjects:
            dev_file = Path(self.financeiq_data_dir) / "dev" / f"{subject}.csv"
            test_file = Path(self.financeiq_data_dir) / "test" / f"{subject}.csv"

            if not dev_file.exists() or not test_file.exists():
                logger.warning(
                    f"Skip subject={subject}, missing file: dev={dev_file.exists()}, test={test_file.exists()}"
                )
                continue

            dev_df = pd.read_csv(dev_file, header=0, index_col=0)
            test_df = pd.read_csv(test_file, header=0, index_col=0)

            prompts = [
                self._build_prompt(subject, dev_df, test_df, i, cot=self.financeiq_cot)
                for i in range(test_df.shape[0])
            ]

            preds = []
            for i in range(0, len(prompts), self.batch_size):
                batch_prompts = prompts[i : i + self.batch_size]
                preds.extend(self._generate_batch(model, tokenizer, batch_prompts))

            sub_total = test_df.shape[0]
            sub_correct = 0
            sub_valid = 0

            answer_col_idx = test_df.shape[1] - 1
            for i, pred_text in enumerate(preds):
                gt = str(test_df.iloc[i, answer_col_idx]).strip()
                clean_pred = str(pred_text).strip() if pred_text else ""
                if clean_pred and clean_pred[0] in self.choices:
                    sub_valid += 1
                    if clean_pred[0] == gt:
                        sub_correct += 1

            sub_acc = (sub_correct / sub_valid) if sub_valid > 0 else 0.0
            subject_acc[subject] = round(sub_acc, 6)
            subject_details[subject] = {
                "num_samples": sub_total,
                "num_valid_results": sub_valid,
                "num_invalid_formatted_answers": sub_total - sub_valid,
                "num_correct": sub_correct,
                "accuracy": round(sub_acc, 6),
            }
            total += sub_total
            correct += sub_correct
            valid_total += sub_valid
            logger.info(
                f"[{subject}] accuracy={sub_acc:.4f} ({sub_correct}/{sub_valid}), "
                f"valid={sub_valid}, invalid={sub_total - sub_valid}"
            )

        overall_acc = (correct / valid_total) if valid_total > 0 else 0.0
        return {
            "metric": "accuracy",
            "accuracy": round(overall_acc, 6),
            "num_samples": total,
            "num_valid_results": valid_total,
            "num_invalid_formatted_answers": total - valid_total,
            "num_correct": correct,
            "subject_accuracy": subject_acc,
            "subject_details": subject_details,
        }

    def run(self, kwargs=None):
        model, tokenizer = self._load_model()
        os.makedirs(self.output_dir, exist_ok=True)

        if self.metric_mode == "financeiq_accuracy":
            logger.info("Computing FinanceIQ accuracy (correct/total)...")
            result = self._run_financeiq_accuracy_eval(model, tokenizer)
            metric_value = float(result["accuracy"])
            logger.info(
                f"✅ FinanceIQ accuracy: {metric_value:.4f} "
                f"({result['num_correct']}/{result['num_samples']})"
            )
        else:
            texts = self._load_texts()
            logger.info(f"Computing perplexity on {len(texts)} samples...")
            ppl = self._compute_perplexity(model, tokenizer, texts)
            logger.info(f"✅ Perplexity: {ppl:.4f}")
            result = {
                "metric": "perplexity",
                "perplexity": round(ppl, 4),
                "num_samples": len(texts),
            }
            metric_value = float(round(ppl, 4))

        out_path = os.path.join(self.output_dir, "eval_result.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        logger.info(f"Results saved to: {out_path}")
        # 返回 (metric_value, result_dict)
        # output[0] 可用于 iter_targets 数值比较
        # output[1] 供 model_feedback_refiner 读取
        return metric_value, result
