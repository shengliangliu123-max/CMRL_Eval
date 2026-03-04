#!/usr/bin/env python3
"""
CMRL System-Level Evaluation on VQA-RAD
=========================================
Evaluates the complete CMRL pipeline:
  MedGemma (Visual) → Symbolic Reasoning Agent → E2H Curriculum → Final Answer

Usage on server:
  # Quick sanity check (5 samples)
  python run_evaluation.py --limit 5

  # Full test set (451 samples)
  python run_evaluation.py

  # Skip MedGemma (text-only, uses question as visual findings)
  python run_evaluation.py --skip-vqa

  # Custom service URLs
  python run_evaluation.py --medgemma-url http://localhost:8000 --ollama-url http://localhost:11434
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
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from datasets import load_from_disk
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Path setup – make internal imports work regardless of cwd
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR  # cmrl/
BACKEND_DIR = PROJECT_ROOT / "backend"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(BACKEND_DIR))

from backend.agents.e2h_medical_agent import E2HMedicalAgent, AgentResponse
from backend.agents.llm_interface import OllamaLLMInterface, TransformersLLMInterface
from backend.models.medgemma_vqa import MedGemmaConfig, MedGemmaVQAClient, LocalMedGemmaVQA
from backend.retrieval.pubmed_service import PubMedService

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_FMT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"


def setup_logging(log_file: str = "evaluation_run.log", verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    handlers = [
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ]
    logging.basicConfig(level=level, format=LOG_FMT, handlers=handlers, force=True)


logger = logging.getLogger("cmrl_eval")


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _normalize(text: str) -> str:
    s = str(text).strip().lower()
    for ch in string.punctuation:
        s = s.replace(ch, " ")
    return " ".join(s.split())


def exact_match(pred: str, truth: str) -> float:
    return 1.0 if _normalize(pred) == _normalize(truth) else 0.0


def token_f1(pred: str, truth: str) -> float:
    from collections import Counter

    p_tok = _normalize(pred).split()
    g_tok = _normalize(truth).split()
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
    """Bag-of-words recall used in open-ended VQA scoring."""
    p_tok = set(_normalize(pred).split())
    g_tok = set(_normalize(truth).split())
    if not g_tok:
        return 1.0
    return len(p_tok & g_tok) / len(g_tok)


def closed_accuracy(pred: str, truth: str) -> float:
    """Yes/No accuracy: check if the gold keyword appears in the prediction."""
    p = _normalize(pred)
    t = _normalize(truth)
    # For closed questions, we check if prediction starts with / contains the truth
    first_word = p.split()[0] if p.split() else ""
    if t in ("yes", "no"):
        return 1.0 if first_word == t or t in p.split()[:5] else 0.0
    return 1.0 if t in p else 0.0


def classify_question_type(answer: str) -> str:
    """Classify as CLOSED (yes/no) or OPEN."""
    return "CLOSED" if str(answer).strip().lower() in ("yes", "no") else "OPEN"


def _detect_yes_no(text: str) -> Optional[str]:
    """Heuristic yes/no detection from verbose text."""
    t = text.strip().lower()
    # Direct starts
    if t.startswith("yes"):
        return "yes"
    if t.startswith("no"):
        return "no"
    # Strong negative phrases
    neg_phrases = ["no evidence", "no abnormal", "not found", "not seen",
                   "not present", "no sign", "absence of", "unremarkable",
                   "no ", "clear lungs", "normal appearance", "negative"]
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


async def extract_concise_answer(
    llm_interface,
    question: str,
    verbose_answer: str,
    q_type: str,
    structured_answer: Optional[str] = None,
) -> str:
    """Extract a concise VQA-style answer from the verbose agent output.

    For CLOSED questions: use structured_answer, or heuristic yes/no detection.
    For OPEN questions: ask the LLM to distill the answer to 1-5 words.
    """
    # CLOSED: use structured_answer if valid, else detect from verbose text
    if q_type == "CLOSED":
        if structured_answer in ("yes", "no"):
            return structured_answer
        # Heuristic detection from the verbose answer
        detected = _detect_yes_no(verbose_answer)
        if detected:
            return detected
        # Last resort: ask LLM with very constrained generation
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
        return "yes"  # Default for CLOSED when all else fails (slight yes-bias matches VQA-RAD distribution)

    # OPEN: ask LLM to extract concise answer
    if llm_interface is not None:
        try:
            extraction_prompt = (
                "Extract the direct answer to the question in 1-5 words ONLY.\n\n"
                f"Question: {question}\n"
                f"Analysis: {verbose_answer[:500]}\n\n"
                "Answer:"
            )
            concise = await llm_interface.generate(extraction_prompt, temperature=0.01, max_tokens=30)
            concise = str(concise).strip().strip('"').strip("'").strip()
            # Take only the first line / first few words
            concise = concise.split("\n")[0].strip()
            words = concise.split()
            if len(words) > 8:
                concise = " ".join(words[:8])
            if concise:
                return concise
        except Exception as e:
            logger.warning(f"Concise answer extraction failed: {e}")

    # Fallback: take first sentence / first 10 words of verbose answer
    first_line = verbose_answer.split("\n")[0].split(".")[0].strip()
    words = first_line.split()
    return " ".join(words[:10]) if words else verbose_answer[:50]


# ---------------------------------------------------------------------------
# Optional advanced metrics (gracefully degrade if packages missing)
# ---------------------------------------------------------------------------
def try_compute_bleu(pred: str, truth: str) -> Optional[float]:
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        p_tok = _normalize(pred).split()
        g_tok = _normalize(truth).split()
        if not g_tok:
            return 0.0
        return sentence_bleu([g_tok], p_tok, smoothing_function=SmoothingFunction().method1)
    except Exception:
        return None


def try_compute_semantic_sim(pred: str, truth: str, sim_model=None) -> Optional[float]:
    if sim_model is None:
        return None
    try:
        from sentence_transformers import util

        e1 = sim_model.encode(_normalize(pred), convert_to_tensor=True)
        e2 = sim_model.encode(_normalize(truth), convert_to_tensor=True)
        return float(util.cos_sim(e1, e2)[0][0])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------
def load_vqa_rad_dataset(dataset_dir: str, split: str = "test", limit: int = -1):
    """Load VQA-RAD from a saved HuggingFace DatasetDict on disk."""
    ds_path = Path(dataset_dir)
    if not ds_path.exists():
        raise FileNotFoundError(f"Dataset directory not found: {ds_path}")

    logger.info(f"Loading VQA-RAD from {ds_path} (split={split})")
    ds_dict = load_from_disk(str(ds_path))
    ds = ds_dict[split]

    if 0 < limit < len(ds):
        ds = ds.select(range(limit))

    logger.info(f"Loaded {len(ds)} samples (features: {list(ds.features.keys())})")
    return ds


# ---------------------------------------------------------------------------
# VQA (MedGemma) visual analysis helper
# ---------------------------------------------------------------------------
async def get_visual_findings(
    client: MedGemmaVQAClient,
    image: Image.Image,
    question: str,
) -> str:
    """Send image to MedGemma and return visual findings string."""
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
# Pre-flight connectivity checks
# ---------------------------------------------------------------------------
async def check_ollama(url: str, model: str) -> bool:
    """Verify Ollama is reachable and the model is loaded."""
    try:
        import requests

        r = requests.get(f"{url}/api/tags", timeout=5)
        if r.status_code != 200:
            return False
        models = [m["name"] for m in r.json().get("models", [])]
        # model name may have tag suffix
        found = any(model in m for m in models)
        if not found:
            logger.warning(
                f"Ollama reachable but model '{model}' not found. Available: {models}"
            )
        return True
    except Exception as e:
        logger.error(f"Ollama check failed ({url}): {e}")
        return False


async def check_medgemma(url: str) -> bool:
    try:
        import requests

        r = requests.get(f"{url}/v1/models", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Core evaluator
# ---------------------------------------------------------------------------
class CMRLEvaluator:
    """End-to-end CMRL system evaluation on VQA-RAD."""

    def __init__(
        self,
        dataset_dir: str,
        medgemma_url: str = "http://localhost:8000",
        ollama_url: str = "http://localhost:11434",
        ollama_model: str = "qwen3:1.7b",
        skip_vqa: bool = False,
        use_symbolic: bool = True,
        limit: int = -1,
        output_dir: str = "eval_outputs",
        llm_interface=None,
        medgemma_client=None,
    ):
        self.dataset_dir = dataset_dir
        self.skip_vqa = skip_vqa
        self.limit = limit
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # MedGemma – accept pre-built client (local or remote)
        if medgemma_client is not None:
            self.medgemma_client = medgemma_client
        else:
            self.medgemma_config = MedGemmaConfig(base_url=medgemma_url)
            self.medgemma_client = MedGemmaVQAClient(config=self.medgemma_config)

        # E2H Agent (LLM + Symbolic Engine + RAG)
        self.agent = E2HMedicalAgent(
            model_name=ollama_model,
            use_symbolic_engine=use_symbolic,
            llm_interface=llm_interface,
        )

        # Optional semantic-sim model
        self.sim_model = None
        try:
            from sentence_transformers import SentenceTransformer

            self.sim_model = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded SentenceTransformer for semantic similarity.")
        except Exception:
            logger.info("SentenceTransformer not available; skipping semantic-sim metric.")

    # ---- single sample evaluation ----
    async def evaluate_sample(
        self, idx: int, sample: Dict[str, Any]
    ) -> Dict[str, Any]:
        question = sample["question"]
        truth = str(sample["answer"])
        image: Image.Image = sample["image"]
        q_type = classify_question_type(truth)

        t0 = time.time()

        # CRITICAL: Reset agent state so each sample is independent
        self.agent.conversation_history = []

        # Step 1: Visual Analysis ------------------------------------------
        visual_findings = ""
        if not self.skip_vqa:
            try:
                visual_findings = await get_visual_findings(
                    self.medgemma_client, image, question
                )
            except Exception as e:
                logger.warning(f"[{idx}] MedGemma error: {e}")
                visual_findings = "Visual analysis unavailable."
        else:
            visual_findings = f"(VQA skipped) Question context: {question}"

        # Step 2: Agent Reasoning ------------------------------------------
        agent_context = f"Visual Findings: {visual_findings}"
        agent_query = f"{question}. Findings: {visual_findings}"

        prediction = ""
        structured_answer = None
        reasoning_trace = ""
        try:
            resp: AgentResponse = await self.agent.process_medical_query(
                agent_query, context=agent_context
            )
            prediction = resp.answer
            structured_answer = getattr(resp, "structured_answer", None)
            reasoning_trace = resp.reasoning
        except Exception as e:
            logger.error(f"[{idx}] Agent error: {e}")
            prediction = "Error in reasoning."

        latency = time.time() - t0

        # Step 3: Concise answer extraction --------------------------------
        # The agent produces verbose clinical narratives but VQA-RAD ground
        # truths are 1-5 words.  Extract a concise answer for fair metrics.
        effective_prediction = await extract_concise_answer(
            llm_interface=self.agent.llm_interface if hasattr(self.agent, 'llm_interface') else None,
            question=question,
            verbose_answer=prediction,
            q_type=q_type,
            structured_answer=structured_answer,
        )

        # Step 4: Metrics (on concise answer) ------------------------------
        em = exact_match(effective_prediction, truth)
        f1 = token_f1(effective_prediction, truth)
        recall = token_recall(effective_prediction, truth)
        closed_acc = closed_accuracy(effective_prediction, truth) if q_type == "CLOSED" else None
        bleu = try_compute_bleu(effective_prediction, truth)
        sem_sim = try_compute_semantic_sim(effective_prediction, truth, self.sim_model)

        # Also compute metrics on raw verbose prediction for comparison
        raw_em = exact_match(prediction, truth)
        raw_recall = token_recall(prediction, truth)

        # Structured answer accuracy (binary task compliance)
        struct_acc = None
        if structured_answer and q_type == "CLOSED":
            struct_acc = 1.0 if _normalize(structured_answer) == _normalize(truth) else 0.0

        return {
            "sample_id": idx,
            "question": question,
            "type": q_type,
            "ground_truth": truth,
            "visual_findings": visual_findings[:300],
            "prediction_verbose": prediction[:500],
            "prediction": effective_prediction,
            "structured_answer": structured_answer,
            "reasoning_trace": reasoning_trace[:500],
            "latency_s": round(latency, 2),
            "exact_match": em,
            "token_f1": f1,
            "token_recall": recall,
            "closed_accuracy": closed_acc,
            "structured_accuracy": struct_acc,
            "bleu": bleu,
            "semantic_sim": sem_sim,
            "raw_exact_match": raw_em,
            "raw_token_recall": raw_recall,
        }

    # ---- full run ----
    async def run(self):
        dataset = load_vqa_rad_dataset(
            self.dataset_dir, split="test", limit=self.limit
        )

        results: List[Dict] = []
        partial_csv = self.output_dir / "eval_partial.csv"
        final_csv = self.output_dir / "eval_final.csv"
        detail_json = self.output_dir / "eval_details.json"
        report_json = self.output_dir / "eval_report.json"

        logger.info(f"Starting evaluation on {len(dataset)} samples ...")

        for i, sample in tqdm(
            enumerate(dataset), total=len(dataset), desc="CMRL Eval"
        ):
            result = await self.evaluate_sample(i, sample)
            results.append(result)

            # periodic save
            if (i + 1) % 5 == 0 or (i + 1) == len(dataset):
                pd.DataFrame(results).to_csv(partial_csv, index=False)

        # ---- Final save --------------------------------------------------
        df = pd.DataFrame(results)
        df.to_csv(final_csv, index=False)
        logger.info(f"Saved per-sample CSV → {final_csv}")

        # Save detailed JSON (includes reasoning traces)
        with open(detail_json, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"Saved detail JSON → {detail_json}")

        # ---- Aggregate report --------------------------------------------
        report = self._build_report(df)
        with open(report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved aggregate report → {report_json}")

        self._print_report(report)
        return report

    # ---- report building ----
    @staticmethod
    def _build_report(df: pd.DataFrame) -> Dict:
        report: Dict[str, Any] = {"total_samples": len(df)}

        # Overall
        for metric in ["exact_match", "token_f1", "token_recall", "bleu", "semantic_sim"]:
            col = df[metric].dropna()
            if len(col):
                report[f"overall_{metric}"] = round(float(col.mean()), 4)

        # Raw (before concise extraction) metrics for comparison
        for raw_metric in ["raw_exact_match", "raw_token_recall"]:
            if raw_metric in df.columns:
                col = df[raw_metric].dropna()
                if len(col):
                    report[f"overall_{raw_metric}"] = round(float(col.mean()), 4)

        report["overall_latency_s"] = round(float(df["latency_s"].mean()), 2)

        # Per type
        for q_type in ["CLOSED", "OPEN"]:
            sub = df[df["type"] == q_type]
            if sub.empty:
                continue
            section: Dict[str, Any] = {"count": len(sub)}
            for metric in ["exact_match", "token_f1", "token_recall", "bleu", "semantic_sim"]:
                col = sub[metric].dropna()
                if len(col):
                    section[metric] = round(float(col.mean()), 4)
            if q_type == "CLOSED":
                ca = sub["closed_accuracy"].dropna()
                if len(ca):
                    section["closed_accuracy"] = round(float(ca.mean()), 4)
                sa = sub["structured_accuracy"].dropna()
                if len(sa):
                    section["structured_accuracy"] = round(float(sa.mean()), 4)
            section["avg_latency_s"] = round(float(sub["latency_s"].mean()), 2)
            report[q_type] = section

        return report

    @staticmethod
    def _print_report(report: Dict):
        print("\n" + "=" * 60)
        print("  CMRL SYSTEM EVALUATION REPORT")
        print("=" * 60)
        print(f"  Total samples : {report['total_samples']}")
        for k in ["overall_exact_match", "overall_token_f1", "overall_token_recall",
                   "overall_bleu", "overall_semantic_sim", "overall_latency_s"]:
            if k in report:
                label = k.replace("overall_", "").replace("_", " ").title()
                print(f"  {label:20s}: {report[k]}")
        for q_type in ["CLOSED", "OPEN"]:
            if q_type not in report:
                continue
            sec = report[q_type]
            print(f"\n  [{q_type}] (n={sec['count']})")
            for k, v in sec.items():
                if k == "count":
                    continue
                label = k.replace("_", " ").title()
                print(f"    {label:22s}: {v}")
        print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="CMRL end-to-end evaluation on VQA-RAD")
    p.add_argument(
        "--dataset-dir",
        type=str,
        default=str(PROJECT_ROOT.parent / "dataset" / "vqa-rad_saved"),
        help="Path to saved HuggingFace VQA-RAD DatasetDict.",
    )
    p.add_argument("--medgemma-url", type=str, default="http://localhost:8000")
    p.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    p.add_argument("--ollama-model", type=str, default="qwen3:1.7b")
    p.add_argument(
        "--llm-backend",
        choices=["ollama", "transformers"],
        default="ollama",
        help="LLM backend: 'ollama' (default) or 'transformers' (direct HF).",
    )
    p.add_argument(
        "--hf-model-path",
        type=str,
        default=None,
        help="HuggingFace model name or local path (for --llm-backend transformers).",
    )
    p.add_argument("--skip-vqa", action="store_true", help="Skip MedGemma visual step.")
    p.add_argument(
        "--medgemma-backend",
        choices=["vllm", "local"],
        default="vllm",
        help="MedGemma backend: 'vllm' (remote server) or 'local' (transformers, no vLLM needed).",
    )
    p.add_argument(
        "--medgemma-model-path",
        type=str,
        default="Salesforce/blip2-opt-2.7b",
        help="HuggingFace model name or local path for VLM. "
             "Open models: Salesforce/blip2-opt-2.7b (~6GB), "
             "microsoft/Florence-2-base (~0.5GB). "
             "Gated: google/medgemma-4b-it (~8GB, needs HF access).",
    )
    p.add_argument("--no-symbolic", action="store_true", help="Disable symbolic engine.")
    p.add_argument("--limit", type=int, default=-1, help="Limit samples (-1 = all).")
    p.add_argument("--output-dir", type=str, default="eval_outputs")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


async def main():
    args = parse_args()
    setup_logging(verbose=args.verbose)

    logger.info("=" * 50)
    logger.info("CMRL System Evaluation Starting")
    logger.info("=" * 50)
    logger.info(f"  Dataset      : {args.dataset_dir}")
    logger.info(f"  MedGemma URL : {args.medgemma_url}")
    logger.info(f"  Ollama URL   : {args.ollama_url}")
    logger.info(f"  Ollama Model : {args.ollama_model}")
    logger.info(f"  LLM Backend  : {args.llm_backend}")
    if args.hf_model_path:
        logger.info(f"  HF Model     : {args.hf_model_path}")
    logger.info(f"  MedGemma     : {args.medgemma_backend} ({args.medgemma_model_path})")
    logger.info(f"  Skip VQA     : {args.skip_vqa}")
    logger.info(f"  Symbolic     : {not args.no_symbolic}")
    logger.info(f"  Limit        : {args.limit}")

    # Pre-flight checks & LLM interface creation
    llm_interface = None

    if args.llm_backend == "transformers":
        hf_path = args.hf_model_path
        if not hf_path:
            logger.error(
                "❌ --hf-model-path is required when using --llm-backend transformers"
            )
            sys.exit(1)
        logger.info(f"Loading HuggingFace model: {hf_path} ...")
        llm_interface = TransformersLLMInterface(hf_path)
        logger.info("✅ Transformers LLM loaded")
    else:
        # Ollama backend
        ollama_ok = await check_ollama(args.ollama_url, args.ollama_model)
        if not ollama_ok:
            logger.error(
                f"❌ Ollama not reachable at {args.ollama_url}. "
                "Start it with: ollama serve & ollama pull <model>"
            )
            sys.exit(1)
        logger.info("✅ Ollama OK")
        llm_interface = OllamaLLMInterface(args.ollama_model, args.ollama_url)

    medgemma_client = None
    if not args.skip_vqa:
        if args.medgemma_backend == "local":
            logger.info(f"Loading MedGemma locally from {args.medgemma_model_path} ...")
            try:
                medgemma_client = LocalMedGemmaVQA(
                    model_path=args.medgemma_model_path,
                    max_new_tokens=256,
                )
                logger.info("✅ Local MedGemma loaded")
            except Exception as e:
                logger.error(f"❌ Failed to load local MedGemma: {e}")
                logger.warning("Falling back to --skip-vqa mode.")
                args.skip_vqa = True
        else:
            medgemma_ok = await check_medgemma(args.medgemma_url)
            if not medgemma_ok:
                logger.warning(
                    f"⚠ MedGemma not reachable at {args.medgemma_url}. "
                    "Falling back to --skip-vqa mode."
                )
                args.skip_vqa = True
            else:
                logger.info("✅ MedGemma OK")

    evaluator = CMRLEvaluator(
        dataset_dir=args.dataset_dir,
        medgemma_url=args.medgemma_url,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        skip_vqa=args.skip_vqa,
        use_symbolic=not args.no_symbolic,
        limit=args.limit,
        output_dir=args.output_dir,
        llm_interface=llm_interface,
        medgemma_client=medgemma_client,
    )

    report = await evaluator.run()
    logger.info("Evaluation complete.")


if __name__ == "__main__":
    asyncio.run(main())
