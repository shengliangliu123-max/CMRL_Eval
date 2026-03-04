#!/usr/bin/env python3
"""
Evaluate LLaVA-Med 7B and Moondream-2B on VQA-RAD TEST split — open-ended questions only.

Open-ended questions have free-form answers (e.g., "chest", "pneumonia", "left lung").
Metrics: Exact Match, Token F1, BLEU-1, Recall (keyword coverage).

Usage (on GPU server):
  cd /data1/CMRL/cmrl
  python scripts/eval_openended_vqa_test.py \
      --llava-model-path microsoft/llava-med-v1.5-mistral-7b \
      --moondream-model-path /data1/CMRL/moondream-2b-medvqa \
      --dataset-dir /data1/CMRL/dataset/vqa-rad_saved \
      --output-dir eval_openended_test

  # Quick sanity check (5 samples)
  python scripts/eval_openended_vqa_test.py --limit 5

  # Single model only
  python scripts/eval_openended_vqa_test.py --models llava
  python scripts/eval_openended_vqa_test.py --models moondream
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
# Text normalization & metrics
# ---------------------------------------------------------------------------
# Medical stopwords: common filler words that shouldn't affect scoring
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "and", "or", "but", "in",
    "on", "at", "to", "for", "of", "with", "by", "from", "it", "its",
    "this", "that", "these", "those", "there", "here",
}


def normalize(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    s = str(text).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def tokenize(text: str) -> List[str]:
    """Tokenize after normalization, optionally removing stopwords."""
    return [w for w in normalize(text).split() if w]


def tokenize_no_stop(text: str) -> List[str]:
    """Tokenize with stopword removal."""
    return [w for w in normalize(text).split() if w and w not in STOPWORDS]


def exact_match(pred: str, truth: str) -> float:
    """Normalized exact match."""
    return 1.0 if normalize(pred) == normalize(truth) else 0.0


def token_f1(pred: str, truth: str) -> float:
    """Token-level F1 score."""
    p_tok = tokenize(pred)
    g_tok = tokenize(truth)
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


def token_recall(pred: str, truth: str) -> float:
    """How many ground truth tokens appear in prediction (keyword coverage)."""
    p_tok = set(tokenize_no_stop(pred))
    g_tok = tokenize_no_stop(truth)
    if not g_tok:
        return 1.0
    if not p_tok:
        return 0.0
    hits = sum(1 for t in g_tok if t in p_tok)
    return hits / len(g_tok)


def bleu1(pred: str, truth: str) -> float:
    """Unigram BLEU (BLEU-1) — precision of prediction tokens in ground truth."""
    p_tok = tokenize(pred)
    g_tok = tokenize(truth)
    if not p_tok:
        return 0.0
    if not g_tok:
        return 0.0
    g_counter = Counter(g_tok)
    p_counter = Counter(p_tok)
    clipped = sum(min(p_counter[w], g_counter[w]) for w in p_counter)
    return clipped / len(p_tok)


def contains_match(pred: str, truth: str) -> float:
    """1.0 if the ground truth answer appears as a substring in prediction."""
    return 1.0 if normalize(truth) in normalize(pred) else 0.0


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_openended_test_samples(dataset_dir: str, limit: int = -1) -> List[Dict]:
    """Load VQA-RAD test split, filter to open-ended (non-binary) questions."""
    from datasets import load_from_disk

    ds_path = Path(dataset_dir)
    print(f"Loading dataset from {ds_path} ...")
    ds_dict = load_from_disk(str(ds_path))
    ds = ds_dict["test"]

    samples = []
    for i, item in enumerate(ds):
        answer = str(item["answer"]).strip().lower()
        # Exclude binary yes/no
        if answer not in ("yes", "no"):
            samples.append({
                "id": i,
                "question": item["question"],
                "answer": item["answer"],
                "image": item["image"],
            })

    print(f"Total test samples: {len(ds)}, Open-ended: {len(samples)}")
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

        qs = question.strip() + " Answer concisely in a few words."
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
            max_new_tokens=128,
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

        for obj in [self.model, getattr(self.model, "text_model", None)]:
            cfg = getattr(obj, "config", None)
            if cfg and hasattr(cfg, "use_cache"):
                cfg.use_cache = True
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg and hasattr(gen_cfg, "use_cache"):
            gen_cfg.use_cache = True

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
        prompt = f"<image>\n\nQuestion: {question} Answer concisely in a few words.\n\nAnswer:"
        inputs_embeds = self.model.input_embeds(prompt, image_embeds, self.tokenizer)

        generated_ids = self._manual_greedy(
            self.model.text_model, inputs_embeds,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=128,
        )
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def _manual_greedy(self, text_model, inputs_embeds, eos_token_id, max_new_tokens=128):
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
    """Run evaluation on open-ended questions, return metrics dict."""

    results = []
    total_time = 0.0

    pred_file = output_dir / f"{model_name}_openended_predictions.jsonl"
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

            em = exact_match(pred, truth)
            f1 = token_f1(pred, truth)
            b1 = bleu1(pred, truth)
            recall = token_recall(pred, truth)
            contain = contains_match(pred, truth)

            record = {
                "sample_id": sample["id"],
                "question": question,
                "ground_truth": truth,
                "prediction": pred[:500],
                "latency_s": round(elapsed, 3),
                "exact_match": em,
                "token_f1": f1,
                "bleu1": b1,
                "recall": recall,
                "contains_match": contain,
            }
            results.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── Aggregate metrics ──
    n = len(results)
    avg_latency = total_time / n if n else 0

    em_scores = [r["exact_match"] for r in results]
    f1_scores = [r["token_f1"] for r in results]
    b1_scores = [r["bleu1"] for r in results]
    recall_scores = [r["recall"] for r in results]
    contain_scores = [r["contains_match"] for r in results]

    # Answer length distribution
    pred_lengths = [len(tokenize(r["prediction"])) for r in results]
    truth_lengths = [len(tokenize(r["ground_truth"])) for r in results]

    metrics = {
        "model": model_name,
        "split": "test",
        "question_type": "open-ended",
        "num_samples": n,
        "exact_match": round(np.mean(em_scores), 4) if em_scores else 0,
        "token_f1": round(np.mean(f1_scores), 4) if f1_scores else 0,
        "bleu1": round(np.mean(b1_scores), 4) if b1_scores else 0,
        "recall": round(np.mean(recall_scores), 4) if recall_scores else 0,
        "contains_match": round(np.mean(contain_scores), 4) if contain_scores else 0,
        "avg_latency_s": round(avg_latency, 3),
        "total_time_s": round(total_time, 2),
        "answer_length": {
            "pred_mean": round(np.mean(pred_lengths), 1) if pred_lengths else 0,
            "pred_median": round(float(np.median(pred_lengths)), 1) if pred_lengths else 0,
            "truth_mean": round(np.mean(truth_lengths), 1) if truth_lengths else 0,
            "truth_median": round(float(np.median(truth_lengths)), 1) if truth_lengths else 0,
        },
    }

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate LLaVA-Med & Moondream on VQA-RAD test open-ended questions"
    )
    p.add_argument(
        "--dataset-dir", type=str,
        default=str(REPO_ROOT / "dataset" / "vqa-rad_saved"),
    )
    p.add_argument(
        "--llava-model-path", type=str,
        default="microsoft/llava-med-v1.5-mistral-7b",
    )
    p.add_argument(
        "--moondream-model-path", type=str,
        default=str(REPO_ROOT / "moondream-2b-medvqa"),
    )
    p.add_argument(
        "--models", type=str, default="both",
        choices=["both", "llava", "moondream"],
    )
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--output-dir", type=str, default="eval_openended_test")
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = load_openended_test_samples(args.dataset_dir, limit=args.limit)
    if not samples:
        print("No open-ended questions found in test split!")
        sys.exit(1)

    all_metrics = {}

    # ── LLaVA-Med ──
    if args.models in ("both", "llava"):
        print("\n" + "=" * 60)
        print("  Evaluating LLaVA-Med v1.5-Mistral-7B (Open-Ended)")
        print("=" * 60)
        llava = LLaVAMedInference(args.llava_model_path, device=args.device)
        metrics = evaluate_model("LLaVA-Med-7B", llava, samples, output_dir)
        all_metrics["LLaVA-Med-7B"] = metrics
        del llava
        torch.cuda.empty_cache()

    # ── Moondream ──
    if args.models in ("both", "moondream"):
        print("\n" + "=" * 60)
        print("  Evaluating Moondream-2B (Open-Ended)")
        print("=" * 60)
        moondream = MoondreamInference(args.moondream_model_path, device=args.device)
        metrics = evaluate_model("Moondream-2B", moondream, samples, output_dir)
        all_metrics["Moondream-2B"] = metrics
        del moondream
        torch.cuda.empty_cache()

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  OPEN-ENDED VQA EVALUATION SUMMARY (TEST SPLIT)")
    print("=" * 60)

    summary_rows = []
    for name, m in all_metrics.items():
        print(f"\n  [{name}]")
        print(f"    Samples          : {m['num_samples']}")
        print(f"    Exact Match      : {m['exact_match']:.4f} ({m['exact_match']*100:.1f}%)")
        print(f"    Token F1         : {m['token_f1']:.4f}")
        print(f"    BLEU-1           : {m['bleu1']:.4f}")
        print(f"    Recall           : {m['recall']:.4f}")
        print(f"    Contains Match   : {m['contains_match']:.4f} ({m['contains_match']*100:.1f}%)")
        print(f"    Avg Latency      : {m['avg_latency_s']:.3f}s")
        al = m["answer_length"]
        print(f"    Pred Length       : mean={al['pred_mean']}, median={al['pred_median']}")
        print(f"    Truth Length      : mean={al['truth_mean']}, median={al['truth_median']}")

        summary_rows.append({
            "Model": name,
            "N": m["num_samples"],
            "Exact_Match": m["exact_match"],
            "Token_F1": m["token_f1"],
            "BLEU1": m["bleu1"],
            "Recall": m["recall"],
            "Contains_Match": m["contains_match"],
            "Avg_Latency_s": m["avg_latency_s"],
        })

    print("\n" + "=" * 60)

    # Save metrics JSON
    metrics_file = output_dir / "openended_eval_metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")

    # Save summary CSV
    try:
        import pandas as pd
        df = pd.DataFrame(summary_rows)
        csv_file = output_dir / "openended_eval_summary.csv"
        df.to_csv(csv_file, index=False)
        print(f"Summary CSV saved to: {csv_file}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
