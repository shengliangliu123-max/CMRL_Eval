#!/usr/bin/env python3
"""
Evaluate CMRL system on VQA-RAD TEST split — open-ended questions only.

CMRL pipeline:  MedGemma (VLM, visual findings) → E2H Agent (Qwen3, reasoning)
Metrics: Exact Match, Token F1, BLEU-1, Recall, Contains Match.

Usage on server:
  cd /data1/CMRL/cmrl

  # Fast mode (VLM + 1 LLM call, recommended for open-ended)
  python scripts/eval_openended_cmrl_test.py \
      --llm-backend transformers \
      --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend local \
      --medgemma-model-path /data1/CMRL/medgemma-4b-it \
      --vqa-fast \
      --output-dir eval_openended_test

  # Full FSM mode (7-state pipeline, slow but shows full framework)
  python scripts/eval_openended_cmrl_test.py \
      --llm-backend transformers \
      --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend local \
      --medgemma-model-path /data1/CMRL/medgemma-4b-it \
      --output-dir eval_openended_test

  # Quick sanity check
  python scripts/eval_openended_cmrl_test.py --limit 5 \
      --llm-backend transformers --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend local --medgemma-model-path /data1/CMRL/medgemma-4b-it \
      --vqa-fast
"""

import argparse
import asyncio
import io
import json
import logging
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent          # cmrl/
REPO_ROOT = PROJECT_ROOT.parent           # CMRL/
BACKEND_DIR = PROJECT_ROOT / "backend"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from backend.agents.e2h_medical_agent import E2HMedicalAgent, AgentResponse
from backend.agents.llm_interface import OllamaLLMInterface, TransformersLLMInterface
from backend.models.medgemma_vqa import MedGemmaConfig, MedGemmaVQAClient, LocalMedGemmaVQA

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
logging.basicConfig(
    level=logging.INFO, format=LOG_FMT,
    handlers=[logging.FileHandler("eval_openended_cmrl.log", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger("cmrl_openended_eval")

# ---------------------------------------------------------------------------
# Text normalization & metrics (same as eval_openended_vqa_test.py)
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "and", "or", "but", "in",
    "on", "at", "to", "for", "of", "with", "by", "from", "it", "its",
    "this", "that", "these", "those", "there", "here",
}


def normalize(text: str) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def tokenize(text: str) -> List[str]:
    return [w for w in normalize(text).split() if w]


def tokenize_no_stop(text: str) -> List[str]:
    return [w for w in normalize(text).split() if w and w not in STOPWORDS]


def exact_match(pred: str, truth: str) -> float:
    return 1.0 if normalize(pred) == normalize(truth) else 0.0


def token_f1(pred: str, truth: str) -> float:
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
    p_tok = set(tokenize_no_stop(pred))
    g_tok = tokenize_no_stop(truth)
    if not g_tok:
        return 1.0
    if not p_tok:
        return 0.0
    hits = sum(1 for t in g_tok if t in p_tok)
    return hits / len(g_tok)


def bleu1(pred: str, truth: str) -> float:
    p_tok = tokenize(pred)
    g_tok = tokenize(truth)
    if not p_tok or not g_tok:
        return 0.0
    g_counter = Counter(g_tok)
    p_counter = Counter(p_tok)
    clipped = sum(min(p_counter[w], g_counter[w]) for w in p_counter)
    return clipped / len(p_tok)


def contains_match(pred: str, truth: str) -> float:
    return 1.0 if normalize(truth) in normalize(pred) else 0.0


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_openended_test_samples(dataset_dir: str, limit: int = -1) -> List[Dict]:
    from datasets import load_from_disk

    ds_path = Path(dataset_dir)
    print(f"Loading dataset from {ds_path} ...")
    ds_dict = load_from_disk(str(ds_path))
    ds = ds_dict["test"]

    samples = []
    for i, item in enumerate(ds):
        answer = str(item["answer"]).strip().lower()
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
# Visual findings helper
# ---------------------------------------------------------------------------
async def get_visual_findings(client, image: Image.Image, question: str) -> str:
    buf = io.BytesIO()
    fmt = image.format or "PNG"
    image.save(buf, format=fmt)
    image_bytes = buf.getvalue()

    prompt = (
        f"Analyze this medical image for the question: '{question}'. "
        "List only the objective clinical findings visible."
    )
    resp = await client.answer_question_async(image_bytes=image_bytes, question=prompt)
    return resp.get("answer", "")


# ---------------------------------------------------------------------------
# Fast open-ended answer (single LLM call, no FSM)
# ---------------------------------------------------------------------------
async def fast_openended_answer(
    llm_interface,
    question: str,
    visual_findings: str,
) -> str:
    """Single-call answer: VLM findings + 1 LLM call for concise answer."""
    prompt = (
        "You are a medical visual question answering assistant.\n"
        f"Visual findings from the medical image: {visual_findings}\n\n"
        f"Question: {question}\n\n"
        "Based ONLY on the visual findings above, answer the question.\n"
        "Give a concise answer in as few words as possible (1-5 words preferred).\n"
        "Answer:"
    )
    try:
        raw = await llm_interface.generate(prompt, temperature=0.01, max_tokens=64)
        # Clean up: take first sentence/line, strip thinking tags
        answer = raw.strip()
        # Remove <think>...</think> if present
        answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
        # Take first line only
        answer = answer.split("\n")[0].strip()
        # Remove leading bullet/dash
        answer = re.sub(r"^[-•*]\s*", "", answer).strip()
        return answer if answer else raw.strip()[:200]
    except Exception as e:
        logger.error(f"Fast open-ended LLM error: {e}")
        return ""


# ---------------------------------------------------------------------------
# Extract concise answer from verbose FSM output
# ---------------------------------------------------------------------------
async def extract_concise_answer(
    llm_interface,
    question: str,
    verbose_answer: str,
) -> str:
    """Extract a short answer from CMRL's verbose clinical output."""
    if not verbose_answer:
        return ""

    # Try LLM extraction
    if llm_interface is not None:
        try:
            prompt = (
                f"Question: {question}\n"
                f"Clinical analysis:\n{verbose_answer[:600]}\n\n"
                "Based on the clinical analysis above, give a concise answer "
                "to the question in 1-5 words. Do not explain.\n"
                "Answer:"
            )
            raw = await llm_interface.generate(prompt, temperature=0.01, max_tokens=32)
            answer = raw.strip()
            answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.DOTALL).strip()
            answer = answer.split("\n")[0].strip()
            if answer:
                return answer
        except Exception:
            pass

    # Fallback: return first sentence of verbose answer
    sentences = re.split(r'[.!?\n]', verbose_answer)
    for s in sentences:
        s = s.strip()
        if len(s) > 3:
            return s[:200]
    return verbose_answer[:200]


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
async def evaluate_cmrl_openended(
    agent: E2HMedicalAgent,
    medgemma_client,
    samples: List[Dict],
    output_dir: Path,
    skip_vqa: bool = False,
    vqa_fast: bool = False,
) -> Dict[str, Any]:
    """Run CMRL on open-ended questions and return metrics."""

    results = []
    total_time = 0.0

    pred_file = output_dir / "CMRL_openended_predictions.jsonl"
    with open(pred_file, "w", encoding="utf-8") as f:
        for sample in tqdm(samples, desc="CMRL Open-Ended Eval"):
            question = sample["question"]
            truth = sample["answer"]
            image = sample["image"]

            t0 = time.time()

            # Reset agent state
            agent.conversation_history = []

            # Step 1: Visual analysis
            visual_findings = ""
            if not skip_vqa and medgemma_client is not None:
                try:
                    visual_findings = await get_visual_findings(
                        medgemma_client, image, question
                    )
                except Exception as e:
                    logger.warning(f"[{sample['id']}] VLM error: {e}")
                    visual_findings = "Visual analysis unavailable."
            else:
                visual_findings = f"(VQA skipped) Question context: {question}"

            # Step 2: Get answer
            prediction = ""
            reasoning_trace = ""

            if vqa_fast:
                # ── Fast mode: single LLM call ──
                prediction = await fast_openended_answer(
                    agent.llm_interface, question, visual_findings
                )
                reasoning_trace = "fast-mode"
            else:
                # ── Full mode: 7-state FSM pipeline ──
                agent_context = f"Visual Findings: {visual_findings}"
                agent_query = (
                    f"{question} "
                    f"Findings: {visual_findings}"
                )
                try:
                    resp: AgentResponse = await agent.process_medical_query(
                        agent_query, context=agent_context
                    )
                    verbose = resp.answer
                    reasoning_trace = resp.reasoning

                    # Extract concise answer from verbose output
                    prediction = await extract_concise_answer(
                        llm_interface=agent.llm_interface,
                        question=question,
                        verbose_answer=verbose,
                    )
                except Exception as e:
                    logger.error(f"[{sample['id']}] Agent error: {e}")
                    prediction = ""

            elapsed = time.time() - t0
            total_time += elapsed

            # Compute metrics
            em = exact_match(prediction, truth)
            f1 = token_f1(prediction, truth)
            b1 = bleu1(prediction, truth)
            recall = token_recall(prediction, truth)
            contain = contains_match(prediction, truth)

            record = {
                "sample_id": sample["id"],
                "question": question,
                "ground_truth": truth,
                "prediction": prediction[:500],
                "latency_s": round(elapsed, 3),
                "exact_match": em,
                "token_f1": f1,
                "bleu1": b1,
                "recall": recall,
                "contains_match": contain,
                "visual_findings": visual_findings[:200],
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

    pred_lengths = [len(tokenize(r["prediction"])) for r in results]
    truth_lengths = [len(tokenize(r["ground_truth"])) for r in results]

    metrics = {
        "model": "CMRL",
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
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate CMRL on VQA-RAD test open-ended questions"
    )
    p.add_argument(
        "--dataset-dir", type=str,
        default=str(REPO_ROOT / "dataset" / "vqa-rad_saved"),
    )
    p.add_argument(
        "--llm-backend", choices=["ollama", "transformers"], default="ollama",
    )
    p.add_argument("--hf-model-path", type=str, default=None)
    p.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    p.add_argument("--ollama-model", type=str, default="qwen3:1.7b")
    p.add_argument("--skip-vqa", action="store_true",
                   help="Skip VLM visual step (text-only).")
    p.add_argument(
        "--medgemma-backend", choices=["vllm", "local"], default="vllm",
    )
    p.add_argument("--medgemma-model-path", type=str, default="Salesforce/blip2-opt-2.7b")
    p.add_argument("--medgemma-url", type=str, default="http://localhost:8000")
    p.add_argument("--no-symbolic", action="store_true", help="Disable symbolic engine.")
    p.add_argument("--vqa-fast", action="store_true",
                   help="Fast mode: skip 7-state FSM, use single LLM call.")
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--output-dir", type=str, default="eval_openended_test")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


async def main():
    args = parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    samples = load_openended_test_samples(args.dataset_dir, limit=args.limit)
    if not samples:
        print("No open-ended questions found in test split!")
        sys.exit(1)

    # Create LLM interface
    llm_interface = None
    if args.llm_backend == "transformers":
        if not args.hf_model_path:
            print("ERROR: --hf-model-path required for --llm-backend transformers")
            sys.exit(1)
        print(f"Loading LLM: {args.hf_model_path} ...")
        llm_interface = TransformersLLMInterface(args.hf_model_path)
        print("✅ LLM loaded")
    else:
        llm_interface = OllamaLLMInterface(args.ollama_model, args.ollama_url)
        print("✅ Using Ollama LLM")

    # Create VLM client
    medgemma_client = None
    vlm_desc = "DISABLED (text-only)"
    if not args.skip_vqa:
        if args.medgemma_backend == "local":
            print(f"Loading local VLM: {args.medgemma_model_path} ...")
            try:
                medgemma_client = LocalMedGemmaVQA(
                    model_path=args.medgemma_model_path, max_new_tokens=256,
                )
                vlm_desc = f"local ({args.medgemma_model_path})"
                print("✅ Local VLM loaded")
            except Exception as e:
                print(f"❌ VLM load failed: {e}. Falling back to --skip-vqa.")
                args.skip_vqa = True
        else:
            medgemma_client = MedGemmaVQAClient(config=MedGemmaConfig(base_url=args.medgemma_url))
            vlm_desc = f"vLLM MedGemma ({args.medgemma_url})"
            print("✅ Using remote MedGemma vLLM")
    else:
        print("⚠️  WARNING: --skip-vqa set. No image input.")

    # Create agent
    agent = E2HMedicalAgent(
        model_name=args.ollama_model,
        use_symbolic_engine=not args.no_symbolic,
        llm_interface=llm_interface,
    )

    # Run evaluation
    print("\n" + "=" * 60)
    print("  Evaluating CMRL System (Open-Ended)")
    print("=" * 60)
    print(f"  LLM       : {args.llm_backend} ({args.hf_model_path or args.ollama_model})")
    print(f"  VLM       : {vlm_desc}")
    print(f"  Symbolic  : {not args.no_symbolic}")
    print(f"  Fast Mode : {args.vqa_fast}")
    print(f"  Samples   : {len(samples)}")
    print("=" * 60 + "\n")

    metrics = await evaluate_cmrl_openended(
        agent=agent,
        medgemma_client=medgemma_client,
        samples=samples,
        output_dir=output_dir,
        skip_vqa=args.skip_vqa,
        vqa_fast=args.vqa_fast,
    )

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  CMRL OPEN-ENDED VQA EVALUATION RESULTS (TEST SPLIT)")
    print("=" * 60)
    print(f"  Samples          : {metrics['num_samples']}")
    print(f"  Exact Match      : {metrics['exact_match']:.4f} ({metrics['exact_match']*100:.1f}%)")
    print(f"  Token F1         : {metrics['token_f1']:.4f}")
    print(f"  BLEU-1           : {metrics['bleu1']:.4f}")
    print(f"  Recall           : {metrics['recall']:.4f}")
    print(f"  Contains Match   : {metrics['contains_match']:.4f} ({metrics['contains_match']*100:.1f}%)")
    print(f"  Avg Latency      : {metrics['avg_latency_s']:.3f}s")
    print(f"  Total Time       : {metrics['total_time_s']:.1f}s")
    al = metrics["answer_length"]
    print(f"  Pred Length       : mean={al['pred_mean']}, median={al['pred_median']}")
    print(f"  Truth Length      : mean={al['truth_mean']}, median={al['truth_median']}")
    print("=" * 60)

    # Save metrics (merge into existing file if present)
    metrics_file = output_dir / "openended_eval_metrics.json"
    all_metrics = {}
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            all_metrics = json.load(f)
    all_metrics["CMRL"] = metrics
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")

    # Save summary CSV
    try:
        import pandas as pd
        rows = []
        for name, m in all_metrics.items():
            rows.append({
                "Model": name,
                "N": m["num_samples"],
                "Exact_Match": m["exact_match"],
                "Token_F1": m["token_f1"],
                "BLEU1": m["bleu1"],
                "Recall": m["recall"],
                "Contains_Match": m["contains_match"],
                "Avg_Latency_s": m["avg_latency_s"],
            })
        df = pd.DataFrame(rows)
        csv_file = output_dir / "openended_eval_summary.csv"
        df.to_csv(csv_file, index=False)
        print(f"Summary CSV saved to: {csv_file}")
    except ImportError:
        pass


if __name__ == "__main__":
    asyncio.run(main())
