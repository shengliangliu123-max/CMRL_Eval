#!/usr/bin/env python3
"""
Evaluate CMRL system on VQA-RAD TEST split — binary (yes/no) questions only.

Outputs are format-compatible with eval_binary_vqa_test.py (LLaVA-Med / Moondream)
so results can be directly merged for comparison.

CMRL pipeline:  MedGemma (VLM, visual findings) → E2H Agent (Qwen3, reasoning)
Images MUST be enabled (--medgemma-backend) for fair comparison with LLaVA-Med/Moondream.

Usage on server:
  cd /data1/CMRL/cmrl

  # ★ RECOMMENDED — MedGemma via remote vLLM server (images enabled)
  python scripts/eval_binary_cmrl_test.py \
      --llm-backend transformers \
      --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend vllm \
      --medgemma-url http://localhost:8000 \
      --output-dir eval_binary_test

  # MedGemma via local transformers (no vLLM server needed)
  python scripts/eval_binary_cmrl_test.py \
      --llm-backend transformers \
      --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend local \
      --medgemma-model-path google/medgemma-4b-it \
      --output-dir eval_binary_test

  # Alternative open VLM (BLIP-2, no HF gating)
  python scripts/eval_binary_cmrl_test.py \
      --llm-backend transformers \
      --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend local \
      --medgemma-model-path Salesforce/blip2-opt-2.7b \
      --output-dir eval_binary_test

  # Text-only (NO image, NOT recommended for fair comparison)
  python scripts/eval_binary_cmrl_test.py \
      --llm-backend transformers \
      --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --skip-vqa \
      --output-dir eval_binary_test

  # Quick sanity check (5 samples)
  python scripts/eval_binary_cmrl_test.py --limit 5 \
      --llm-backend transformers --hf-model-path /data1/CMRL/cmrl/Qwen3-1.7B \
      --medgemma-backend local --medgemma-model-path Salesforce/blip2-opt-2.7b
"""

import argparse
import asyncio
import io
import json
import logging
import os
import re
import string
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
    handlers=[logging.FileHandler("eval_binary_cmrl.log", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)],
    force=True,
)
logger = logging.getLogger("cmrl_binary_eval")

# ---------------------------------------------------------------------------
# Metric helpers (same as eval_binary_vqa_test.py for consistency)
# ---------------------------------------------------------------------------
YES_SET = {"yes", "y", "true", "1"}
NO_SET = {"no", "n", "false", "0"}


def normalize(text: str) -> str:
    s = str(text).strip().lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def extract_yes_no(text: str) -> Optional[str]:
    """Extract yes/no from potentially verbose model answer."""
    t = normalize(text)
    words = t.split()
    if not words:
        return None
    if words[0] in YES_SET:
        return "yes"
    if words[0] in NO_SET:
        return "no"
    for w in words[:5]:
        if w in YES_SET:
            return "yes"
        if w in NO_SET:
            return "no"
    return None


def _detect_yes_no_heuristic(text: str) -> Optional[str]:
    """Keyword-based yes/no detection from verbose clinical narratives."""
    t = text.strip().lower()
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    neg_phrases = ["no evidence", "no abnormal", "not found", "not seen",
                   "not present", "no sign", "absence of", "unremarkable",
                   "clear lungs", "normal appearance", "negative"]
    pos_phrases = ["is present", "are present", "observed", "confirmed",
                   "identified", "there is", "evidence of", "aneurysm",
                   "consolidation", "opacity", "effusion", "fracture"]
    neg = any(p in t for p in neg_phrases)
    pos = any(p in t for p in pos_phrases)
    if neg and not pos:
        return "no"
    if pos and not neg:
        return "yes"
    return None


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


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_binary_test_samples(dataset_dir: str, limit: int = -1) -> List[Dict]:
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
# CMRL binary answer extraction (multi-layer)
# ---------------------------------------------------------------------------
async def extract_binary_answer(
    llm_interface,
    question: str,
    verbose_answer: str,
    structured_answer: Optional[str] = None,
) -> str:
    """Extract yes/no from CMRL's verbose output using multiple strategies.

    Priority:
      1. structured_answer from agent (if valid yes/no)
      2. Heuristic keyword detection from verbose answer
      3. LLM-based extraction (constrained)
      4. Default: "yes"
    """
    # Layer 1: structured_answer from agent
    if structured_answer in ("yes", "no"):
        return structured_answer

    # Layer 2: heuristic detection
    detected = _detect_yes_no_heuristic(verbose_answer)
    if detected:
        return detected

    # Layer 3: LLM extraction
    if llm_interface is not None:
        try:
            prompt = (
                f"Question: {question}\n"
                f"Analysis: {verbose_answer[:500]}\n\n"
                "Based on the analysis above, is the answer YES or NO?\n"
                "Answer (one word):"
            )
            raw = await llm_interface.generate(prompt, temperature=0.01, max_tokens=10)
            raw_lower = raw.strip().lower()
            if "yes" in raw_lower.split()[:3]:
                return "yes"
            if "no" in raw_lower.split()[:3]:
                return "no"
        except Exception:
            pass

    # Layer 4: word-frequency fallback (no bias toward either side)
    lower = verbose_answer.lower()
    yes_signals = sum(lower.count(w) for w in ["yes", "present", "confirmed", "found", "positive"])
    no_signals = sum(lower.count(w) for w in ["no", "absent", "normal", "negative", "unremarkable"])
    return "yes" if yes_signals > no_signals else "no"


# ---------------------------------------------------------------------------
# Fast binary answer (single LLM call, no FSM)
# ---------------------------------------------------------------------------
async def fast_binary_answer(
    llm_interface,
    question: str,
    visual_findings: str,
) -> str:
    """Single-call yes/no answer: VLM findings + 1 LLM call.

    Replaces the 7-state FSM pipeline for simple binary VQA tasks.
    """
    prompt = (
        "You are a medical visual question answering assistant.\n"
        f"Visual findings from the medical image: {visual_findings}\n\n"
        f"Question: {question}\n\n"
        "Based ONLY on the visual findings above, answer the question.\n"
        "You MUST answer with exactly one word: yes or no.\n"
        "Answer:"
    )
    try:
        raw = await llm_interface.generate(prompt, temperature=0.01, max_tokens=16)
        raw_lower = raw.strip().lower()
        # Take first meaningful token
        for tok in raw_lower.split()[:5]:
            tok_clean = tok.strip(".,!?\"'")
            if tok_clean in YES_SET:
                return "yes"
            if tok_clean in NO_SET:
                return "no"
    except Exception as e:
        logger.error(f"Fast binary LLM error: {e}")
    return "no"  # neutral default


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------
async def evaluate_cmrl_binary(
    agent: E2HMedicalAgent,
    medgemma_client,
    samples: List[Dict],
    output_dir: Path,
    skip_vqa: bool = False,
    vqa_fast: bool = False,
) -> Dict[str, Any]:
    """Run CMRL on binary yes/no questions and return metrics."""

    results = []
    total_time = 0.0
    correct = 0
    total = 0

    pred_file = output_dir / "CMRL_binary_predictions.jsonl"
    with open(pred_file, "w", encoding="utf-8") as f:
        for sample in tqdm(samples, desc="CMRL Binary Eval"):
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

            # Step 2: Agent reasoning
            prediction = ""
            structured_answer = None
            reasoning_trace = ""

            if vqa_fast:
                # ── Fast mode: single LLM call (VLM + 1 LLM) ──
                pred_yn = await fast_binary_answer(
                    agent.llm_interface, question, visual_findings
                )
                prediction = pred_yn
                structured_answer = pred_yn
                reasoning_trace = "fast-mode"
            else:
                # ── Full mode: 7-state FSM pipeline ──
                agent_context = f"Visual Findings: {visual_findings}"
                agent_query = (
                    f"{question} Answer with only yes or no. "
                    f"Findings: {visual_findings}"
                )
                try:
                    resp: AgentResponse = await agent.process_medical_query(
                        agent_query, context=agent_context
                    )
                    prediction = resp.answer
                    structured_answer = getattr(resp, "structured_answer", None)
                    reasoning_trace = resp.reasoning
                except Exception as e:
                    logger.error(f"[{sample['id']}] Agent error: {e}")
                    prediction = "Error in reasoning."

            elapsed = time.time() - t0
            total_time += elapsed

            # Step 3: Extract binary answer
            if vqa_fast:
                pass  # pred_yn already set above
            else:
                pred_yn = await extract_binary_answer(
                    llm_interface=agent.llm_interface if hasattr(agent, 'llm_interface') else None,
                    question=question,
                    verbose_answer=prediction,
                    structured_answer=structured_answer,
                )
            truth_yn = normalize(truth)

            is_correct = (pred_yn == truth_yn)
            if is_correct:
                correct += 1
            total += 1

            record = {
                "sample_id": sample["id"],
                "question": question,
                "ground_truth": truth,
                "raw_prediction": prediction[:500],
                "structured_answer": structured_answer,
                "extracted_yn": pred_yn,
                "correct": is_correct,
                "latency_s": round(elapsed, 3),
                "exact_match": 1.0 if pred_yn == truth_yn else 0.0,
                "token_f1": token_f1(pred_yn, truth_yn),
                "binary_accuracy": 1.0 if is_correct else 0.0,
                "visual_findings": visual_findings[:200],
            }
            results.append(record)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── Aggregate metrics ──
    n = len(results)
    avg_latency = total_time / n if n else 0
    accuracy = correct / total if total else 0

    em_scores = [r["exact_match"] for r in results]
    f1_scores = [r["token_f1"] for r in results]

    pred_yes = sum(1 for r in results if r["extracted_yn"] == "yes")
    pred_no = sum(1 for r in results if r["extracted_yn"] == "no")
    pred_unknown = sum(1 for r in results if r["extracted_yn"] not in ("yes", "no"))
    truth_yes = sum(1 for r in results if normalize(r["ground_truth"]) == "yes")
    truth_no = sum(1 for r in results if normalize(r["ground_truth"]) == "no")

    yes_correct = sum(1 for r in results if normalize(r["ground_truth"]) == "yes" and r["correct"])
    no_correct = sum(1 for r in results if normalize(r["ground_truth"]) == "no" and r["correct"])
    yes_acc = yes_correct / truth_yes if truth_yes else 0
    no_acc = no_correct / truth_no if truth_no else 0

    # Structured answer stats
    sa_valid = sum(1 for r in results if r.get("structured_answer") in ("yes", "no"))
    sa_correct = sum(1 for r in results
                     if r.get("structured_answer") in ("yes", "no")
                     and r["structured_answer"] == normalize(r["ground_truth"]))

    metrics = {
        "model": "CMRL",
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
        "structured_answer_stats": {
            "valid_count": sa_valid,
            "correct_count": sa_correct,
            "accuracy": round(sa_correct / sa_valid, 4) if sa_valid > 0 else None,
        },
    }

    return metrics


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate CMRL on VQA-RAD test binary (yes/no) questions"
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
                   help="Skip MedGemma visual step (text-only, NOT recommended for fair comparison).")
    p.add_argument(
        "--medgemma-backend", choices=["vllm", "local"], default="vllm",
        help="MedGemma backend: 'vllm' (remote server) or 'local' (transformers).",
    )
    p.add_argument("--medgemma-model-path", type=str, default="Salesforce/blip2-opt-2.7b",
                   help="HuggingFace model or local path for local VLM. "
                        "Open: Salesforce/blip2-opt-2.7b (~6GB), "
                        "microsoft/Florence-2-base (~0.5GB). "
                        "Gated: google/medgemma-4b-it (~8GB, needs HF access).")
    p.add_argument("--medgemma-url", type=str, default="http://localhost:8000",
                   help="URL for remote vLLM MedGemma server.")
    p.add_argument("--no-symbolic", action="store_true", help="Disable symbolic engine.")
    p.add_argument("--vqa-fast", action="store_true",
                   help="Fast mode: skip 7-state FSM, use single LLM call for yes/no. "
                        "Much faster (~5s vs ~280s per sample) and better for binary VQA.")
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--output-dir", type=str, default="eval_binary_test")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


async def main():
    args = parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    samples = load_binary_test_samples(args.dataset_dir, limit=args.limit)
    if not samples:
        print("No binary yes/no questions found in test split!")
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

    # Create MedGemma VLM client (framework's original visual module)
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
        print("⚠️  WARNING: --skip-vqa set. No image input. NOT comparable to LLaVA-Med/Moondream.")

    # Create agent
    agent = E2HMedicalAgent(
        model_name=args.ollama_model,
        use_symbolic_engine=not args.no_symbolic,
        llm_interface=llm_interface,
    )

    # Run evaluation
    print("\n" + "=" * 60)
    print("  Evaluating CMRL System (Binary Yes/No)")
    print("=" * 60)
    print(f"  LLM       : {args.llm_backend} ({args.hf_model_path or args.ollama_model})")
    print(f"  VLM       : {vlm_desc}")
    print(f"  Symbolic  : {not args.no_symbolic}")
    print(f"  Fast Mode : {args.vqa_fast}")
    print(f"  Samples   : {len(samples)}")
    print("=" * 60 + "\n")

    metrics = await evaluate_cmrl_binary(
        agent=agent,
        medgemma_client=medgemma_client,
        samples=samples,
        output_dir=output_dir,
        skip_vqa=args.skip_vqa,
        vqa_fast=args.vqa_fast,
    )

    # ── Summary ──
    print("\n" + "=" * 60)
    print("  CMRL BINARY VQA EVALUATION RESULTS (TEST SPLIT)")
    print("=" * 60)
    print(f"  Samples          : {metrics['num_samples']}")
    print(f"  Binary Accuracy  : {metrics['binary_accuracy']:.4f} ({metrics['binary_accuracy']*100:.1f}%)")
    print(f"  Exact Match      : {metrics['exact_match']:.4f}")
    print(f"  Token F1         : {metrics['token_f1']:.4f}")
    print(f"  Avg Latency      : {metrics['avg_latency_s']:.3f}s")
    print(f"  Total Time       : {metrics['total_time_s']:.1f}s")
    bias = metrics["yes_no_bias"]
    print(f"  Pred Yes/No/Unk  : {bias['pred_yes']}/{bias['pred_no']}/{bias['pred_unknown']}")
    print(f"  Truth Yes/No     : {bias['truth_yes']}/{bias['truth_no']}")
    by_label = metrics["accuracy_by_label"]
    print(f"  Yes Accuracy     : {by_label['yes_accuracy']:.4f}")
    print(f"  No Accuracy      : {by_label['no_accuracy']:.4f}")
    sa = metrics["structured_answer_stats"]
    print(f"  Structured Ans   : {sa['valid_count']}/{metrics['num_samples']} valid, "
          f"acc={sa['accuracy'] if sa['accuracy'] is not None else 'N/A'}")
    print("=" * 60)

    # Save metrics (merge into existing file if present)
    metrics_file = output_dir / "binary_eval_metrics.json"
    all_metrics = {}
    if metrics_file.exists():
        with open(metrics_file, "r", encoding="utf-8") as f:
            all_metrics = json.load(f)
    all_metrics["CMRL"] = metrics
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved to: {metrics_file}")

    # Save/update summary CSV
    try:
        import pandas as pd
        rows = []
        for name, m in all_metrics.items():
            rows.append({
                "Model": name,
                "N": m["num_samples"],
                "Binary_Acc": m["binary_accuracy"],
                "Exact_Match": m["exact_match"],
                "Token_F1": m["token_f1"],
                "Avg_Latency_s": m["avg_latency_s"],
                "Yes_Acc": m["accuracy_by_label"]["yes_accuracy"],
                "No_Acc": m["accuracy_by_label"]["no_accuracy"],
            })
        df = pd.DataFrame(rows)
        csv_file = output_dir / "binary_eval_summary.csv"
        df.to_csv(csv_file, index=False)
        print(f"Summary CSV saved to: {csv_file}")
    except ImportError:
        pass


if __name__ == "__main__":
    asyncio.run(main())
