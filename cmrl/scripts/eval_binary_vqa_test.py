#!/usr/bin/env python3
"""
Evaluate LLaVA-Med 7B and Moondream-2B on VQA-RAD TEST split — binary (yes/no) questions only.

Usage (on GPU server):
  cd /data1/CMRL/cmrl
  python scripts/eval_binary_vqa_test.py \
      --llava-model-path microsoft/llava-med-v1.5-mistral-7b \
      --moondream-model-path /data1/CMRL/moondream-2b-medvqa \
      --dataset-dir /data1/CMRL/dataset/vqa-rad_saved \
      --output-dir eval_binary_test

  # Quick sanity check (5 samples)
  python scripts/eval_binary_vqa_test.py --limit 5

  # Single model only
  python scripts/eval_binary_vqa_test.py --models llava
  python scripts/eval_binary_vqa_test.py --models moondream
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent          # cmrl/
REPO_ROOT = PROJECT_ROOT.parent           # CMRL/
LLAVA_ROOT = REPO_ROOT / "LLaVA-Med"

sys.path.insert(0, str(LLAVA_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
YES_SET = {"yes", "y", "true", "1"}
NO_SET = {"no", "n", "false", "0"}


def normalize(text: str) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def extract_yes_no(text: str) -> Optional[str]:
    """Extract yes/no from a potentially verbose model answer."""
    t = normalize(text)
    words = t.split()
    if not words:
        return None
    # Check first word
    if words[0] in YES_SET:
        return "yes"
    if words[0] in NO_SET:
        return "no"
    # Check first 5 words
    for w in words[:5]:
        if w in YES_SET:
            return "yes"
        if w in NO_SET:
            return "no"
    return None


def exact_match(pred: str, truth: str) -> float:
    return 1.0 if normalize(pred) == normalize(truth) else 0.0


def token_f1(pred: str, truth: str) -> float:
    p_tok = normalize(pred).split()
    g_tok = normalize(truth).split()
    if not p_tok and not g_tok:
        return 1.0
    if not p_tok or not g_tok:
        return 0.0
    common = sum((Counter(p_tok) & Counter(g_tok)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_tok)
    rec = common / len(g_tok)
    return 2 * prec * rec / (prec + rec)


def binary_accuracy(pred: str, truth: str) -> float:
    """Yes/No accuracy: extract yes/no from prediction, compare to truth."""
    pred_yn = extract_yes_no(pred)
    truth_yn = normalize(truth)
    if truth_yn not in ("yes", "no"):
        return 0.0
    if pred_yn is None:
        return 0.0
    return 1.0 if pred_yn == truth_yn else 0.0


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_binary_test_samples(dataset_dir: str, limit: int = -1) -> List[Dict]:
    """Load VQA-RAD test split, filter to binary yes/no questions only."""
    from datasets import load_from_disk

    ds_path = Path(dataset_dir)
    print(f"Loading dataset from {ds_path} ...")
    ds_dict = load_from_disk(str(ds_path))
    ds = ds_dict["test"]

    samples = []
    for i, item in enumerate(ds):
        answer = str(item["answer"]).strip().lower()
        if answer in ("yes", "no"):
            samples.append({
                "id": i,
                "question": item["question"],
                "answer": item["answer"],
                "image": item["image"],
            })

    print(f"Total test samples: {len(ds)}, Binary (yes/no): {len(samples)}")
    if 0 < limit < len(samples):
        samples = samples[:limit]
        print(f"Limited to {limit} samples")

    return samples


# ---------------------------------------------------------------------------
# LLaVA-Med inference
# ---------------------------------------------------------------------------
class LLaVAMedInference:
    """LLaVA-Med v1.5-Mistral-7B inference wrapper."""

    def __init__(self, model_path: str, device: str = "cuda"):
        from llava.model.builder import load_pretrained_model
        from llava.mm_utils import get_model_name_from_path

        model_name = get_model_name_from_path(model_path)
        print(f"Loading LLaVA-Med: {model_path} (name={model_name})")

        self.tokenizer, self.model, self.image_processor, self.context_len = \
            load_pretrained_model(model_path, None, model_name, device=device)
        self.device = device
        self.model_name = model_name
        self.conv_mode = "mistral_instruct"
        print(f"LLaVA-Med loaded on {device}")

    @torch.inference_mode()
    def predict(self, image: Image.Image, question: str) -> str:
        from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, \
            DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
        from llava.conversation import conv_templates, SeparatorStyle
        from llava.mm_utils import tokenizer_image_token, process_images, \
            KeywordsStoppingCriteria

        image = image.convert("RGB")

        qs = question.strip() + " Answer with only yes or no."
        if self.model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n' + qs

        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        input_ids = tokenizer_image_token(
            prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).to(self.device)

        image_tensor = process_images(
            [image], self.image_processor, self.model.config
        )[0]

        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)

        output_ids = self.model.generate(
            input_ids,
            images=image_tensor.unsqueeze(0).half().to(self.device),
            do_sample=False,
            temperature=0,
            max_new_tokens=256,
            use_cache=True,
            stopping_criteria=[stopping_criteria],
        )

        output = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return output


# ---------------------------------------------------------------------------
# Moondream inference
# ---------------------------------------------------------------------------
class MoondreamInference:
    """Moondream-2B inference wrapper with manual greedy decode."""

    REVISION = "b767709059b614919dcb7c4932a087ad4c5130c9"

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "float16"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        try:
            from transformers.cache_utils import DynamicCache
            self.DynamicCache = DynamicCache
        except ImportError:
            self.DynamicCache = None

        print(f"Loading Moondream: {model_path}")

        use_cuda = torch.cuda.is_available() and device in ("auto", "cuda")
        self.device = "cuda" if use_cuda else "cpu"

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        load_dtype = dtype_map.get(dtype, torch.float16) if use_cuda else torch.float32

        # Avoid SDPA layout issues
        if use_cuda:
            try:
                torch.backends.cuda.enable_flash_sdp(False)
                torch.backends.cuda.enable_mem_efficient_sdp(False)
                torch.backends.cuda.enable_math_sdp(True)
            except Exception:
                pass

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False,
            revision=self.REVISION,
        )

        self.model, _ = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True,
            revision=self.REVISION, code_revision=self.REVISION,
            ignore_mismatched_sizes=False, output_loading_info=True,
            low_cpu_mem_usage=False, device_map=None,
            torch_dtype=load_dtype, attn_implementation="eager",
        )
        self.model = self.model.to(self.device)
        self.model.eval()

        # Enable KV-cache
        for obj in [self.model, getattr(self.model, "text_model", None)]:
            cfg = getattr(obj, "config", None)
            if cfg and hasattr(cfg, "use_cache"):
                cfg.use_cache = True
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg and hasattr(gen_cfg, "use_cache"):
            gen_cfg.use_cache = True

        # Force eager attention
        for obj in [self.model, getattr(self.model, "text_model", None)]:
            cfg = getattr(obj, "config", None)
            if cfg:
                try:
                    cfg._attn_implementation = "eager"
                except Exception:
                    pass

        print(f"Moondream loaded on {self.device}")

    @torch.inference_mode()
    def predict(self, image: Image.Image, question: str) -> str:
        image = image.convert("RGB")
        image_embeds = self.model.encode_image(image)
        prompt = f"<image>\n\nQuestion: {question} Answer with only yes or no.\n\nAnswer:"
        inputs_embeds = self.model.input_embeds(prompt, image_embeds, self.tokenizer)

        generated_ids = self._manual_greedy(
            self.model.text_model, inputs_embeds,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=256,
        )
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _manual_greedy(self, text_model, inputs_embeds, eos_token_id, max_new_tokens=256):
        """Manual greedy decode to avoid DynamicCache dimension issues."""
        device = inputs_embeds.device
        generated = []
        prompt_len = inputs_embeds.shape[1]

        try:
            init_cache = self.DynamicCache() if self.DynamicCache else None
        except Exception:
            init_cache = None

        outputs = text_model(
            inputs_embeds=inputs_embeds,
            past_key_values=init_cache,
            use_cache=True, return_dict=True,
        )
        past = outputs.past_key_values
        next_id = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        generated.append(next_id.item())

        if next_id.item() == eos_token_id:
            return generated

        for step in range(1, max_new_tokens):
            pos = torch.tensor([[prompt_len + step - 1]], device=device, dtype=torch.long)
            outputs = text_model(
                input_ids=next_id, position_ids=pos,
                past_key_values=past, use_cache=True, return_dict=True,
            )
            past = outputs.past_key_values
            next_id = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(next_id.item())
            if next_id.item() == eos_token_id:
                break

        return generated


# ---------------------------------------------------------------------------
# Evaluation core
# ---------------------------------------------------------------------------
def evaluate_model(
    model_name: str,
    model,
    samples: List[Dict],
    output_dir: Path,
) -> Dict[str, Any]:
    """Run evaluation on binary yes/no questions, return metrics dict."""

    results = []
    total_time = 0.0
    correct = 0
    total = 0

    pred_file = output_dir / f"{model_name}_binary_predictions.jsonl"
    with open(pred_file, "w", encoding="utf-8") as f:
        for sample in tqdm(samples, desc=f"{model_name} inference"):
            question = sample["question"]
            truth = sample["answer"]
            image = sample["image"]

            t0 = time.time()
            try:
                pred = model.predict(image, question)
            except Exception as e:
                print(f"  [ERROR] sample {sample['id']}: {e}")
                pred = "error"
            elapsed = time.time() - t0
            total_time += elapsed

            # Extract yes/no
            pred_yn = extract_yes_no(pred) or "unknown"
            truth_yn = normalize(truth)

            is_correct = (pred_yn == truth_yn)
            if is_correct:
                correct += 1
            total += 1

            record = {
                "sample_id": sample["id"],
                "question": question,
                "ground_truth": truth,
                "raw_prediction": pred,
                "extracted_yn": pred_yn,
                "correct": is_correct,
                "latency_s": round(elapsed, 3),
                "exact_match": exact_match(pred_yn, truth_yn),
                "token_f1": token_f1(pred, truth),
                "binary_accuracy": 1.0 if is_correct else 0.0,
            }
            results.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── Aggregate metrics ──
    n = len(results)
    avg_latency = total_time / n if n else 0
    accuracy = correct / total if total else 0

    em_scores = [r["exact_match"] for r in results]
    f1_scores = [r["token_f1"] for r in results]

    # Yes/No bias analysis
    pred_yes = sum(1 for r in results if r["extracted_yn"] == "yes")
    pred_no = sum(1 for r in results if r["extracted_yn"] == "no")
    pred_unknown = sum(1 for r in results if r["extracted_yn"] == "unknown")
    truth_yes = sum(1 for r in results if normalize(r["ground_truth"]) == "yes")
    truth_no = sum(1 for r in results if normalize(r["ground_truth"]) == "no")

    # Accuracy by truth label
    yes_correct = sum(1 for r in results if normalize(r["ground_truth"]) == "yes" and r["correct"])
    no_correct = sum(1 for r in results if normalize(r["ground_truth"]) == "no" and r["correct"])
    yes_acc = yes_correct / truth_yes if truth_yes else 0
    no_acc = no_correct / truth_no if truth_no else 0

    metrics = {
        "model": model_name,
        "split": "test",
        "question_type": "binary (yes/no)",
        "num_samples": n,
        "binary_accuracy": round(accuracy, 4),
        "exact_match": round(np.mean(em_scores), 4) if em_scores else 0,
        "token_f1": round(np.mean(f1_scores), 4) if f1_scores else 0,
        "avg_latency_s": round(avg_latency, 3),
        "total_time_s": round(total_time, 2),
        "yes_no_bias": {
            "pred_yes": pred_yes,
            "pred_no": pred_no,
            "pred_unknown": pred_unknown,
            "truth_yes": truth_yes,
            "truth_no": truth_no,
        },
        "accuracy_by_label": {
            "yes_accuracy": round(yes_acc, 4),
            "no_accuracy": round(no_acc, 4),
        },
    }

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate LLaVA-Med & Moondream on VQA-RAD test binary questions"
    )
    p.add_argument(
        "--dataset-dir", type=str,
        default=str(REPO_ROOT / "dataset" / "vqa-rad_saved"),
        help="Path to saved HuggingFace VQA-RAD DatasetDict.",
    )
    p.add_argument(
        "--llava-model-path", type=str,
        default="microsoft/llava-med-v1.5-mistral-7b",
        help="LLaVA-Med model path (HF hub ID or local dir).",
    )
    p.add_argument(
        "--moondream-model-path", type=str,
        default=str(REPO_ROOT / "moondream-2b-medvqa"),
        help="Moondream model path (local dir).",
    )
    p.add_argument(
        "--models", type=str, default="both",
        choices=["both", "llava", "moondream"],
        help="Which model(s) to evaluate.",
    )
    p.add_argument("--limit", type=int, default=-1, help="Limit samples (-1 = all).")
    p.add_argument("--output-dir", type=str, default="eval_binary_test")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    samples = load_binary_test_samples(args.dataset_dir, limit=args.limit)
    if not samples:
        print("No binary yes/no questions found in test split!")
        sys.exit(1)

    all_metrics = {}

    # ── LLaVA-Med ──
    if args.models in ("both", "llava"):
        print("\n" + "=" * 60)
        print("  Evaluating LLaVA-Med v1.5-Mistral-7B")
        print("=" * 60)
        llava = LLaVAMedInference(args.llava_model_path, device=args.device)
        metrics = evaluate_model("LLaVA-Med-7B", llava, samples, output_dir)
        all_metrics["LLaVA-Med-7B"] = metrics
        # Free GPU memory
        del llava
        torch.cuda.empty_cache()

    # ── Moondream ──
    if args.models in ("both", "moondream"):
        print("\n" + "=" * 60)
        print("  Evaluating Moondream-2B")
        print("=" * 60)
        moondream = MoondreamInference(args.moondream_model_path, device=args.device)
        metrics = evaluate_model("Moondream-2B", moondream, samples, output_dir)
        all_metrics["Moondream-2B"] = metrics
        del moondream
        torch.cuda.empty_cache()

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  BINARY VQA EVALUATION SUMMARY (TEST SPLIT)")
    print("=" * 60)

    summary_rows = []
    for name, m in all_metrics.items():
        print(f"\n  [{name}]")
        print(f"    Samples          : {m['num_samples']}")
        print(f"    Binary Accuracy  : {m['binary_accuracy']:.4f} ({m['binary_accuracy']*100:.1f}%)")
        print(f"    Exact Match      : {m['exact_match']:.4f}")
        print(f"    Token F1         : {m['token_f1']:.4f}")
        print(f"    Avg Latency      : {m['avg_latency_s']:.3f}s")
        print(f"    Total Time       : {m['total_time_s']:.1f}s")
        bias = m["yes_no_bias"]
        print(f"    Pred Yes/No/Unk  : {bias['pred_yes']}/{bias['pred_no']}/{bias['pred_unknown']}")
        print(f"    Truth Yes/No     : {bias['truth_yes']}/{bias['truth_no']}")
        by_label = m["accuracy_by_label"]
        print(f"    Yes Accuracy     : {by_label['yes_accuracy']:.4f}")
        print(f"    No Accuracy      : {by_label['no_accuracy']:.4f}")

        summary_rows.append({
            "Model": name,
            "N": m["num_samples"],
            "Binary_Acc": m["binary_accuracy"],
            "Exact_Match": m["exact_match"],
            "Token_F1": m["token_f1"],
            "Avg_Latency_s": m["avg_latency_s"],
            "Yes_Acc": by_label["yes_accuracy"],
            "No_Acc": by_label["no_accuracy"],
        })

    print("\n" + "=" * 60)

    # Save metrics JSON
    metrics_file = output_dir / "binary_eval_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")

    # Save summary CSV
    try:
        import pandas as pd
        df = pd.DataFrame(summary_rows)
        csv_file = output_dir / "binary_eval_summary.csv"
        df.to_csv(csv_file, index=False)
        print(f"Summary CSV saved to: {csv_file}")
    except ImportError:
        pass

    # Save per-sample predictions are already saved during evaluation


if __name__ == "__main__":
    main()
