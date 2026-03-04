"""MedGemma VQA client – supports both remote vLLM servers and local transformers."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from functools import partial
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import requests

logger = logging.getLogger(__name__)


@dataclass
class MedGemmaConfig:
    """Configuration for MedGemma vLLM endpoint."""

    base_url: str = "http://localhost:8000"
    model_name: str = "medgemma-4b-it_Q4_K_M"
    max_tokens: int = 512
    temperature: float = 0.2
    top_p: float = 0.95
    timeout: int = 180
    api_key: Optional[str] = None


class MedGemmaVQAClient:
    """Client that sends multimodal prompts to a MedGemma model served by vLLM."""

    def __init__(self, config: Optional[MedGemmaConfig] = None) -> None:
        self.config = config or MedGemmaConfig()
        self._session = requests.Session()

    @staticmethod
    def _encode_image(image_bytes: bytes, mime_type: str) -> str:
        base64_image = base64.b64encode(image_bytes).decode("utf-8")
        return f"data:{mime_type};base64,{base64_image}"

    def _chat_completion(self, user_segments: List[Dict]) -> Dict:
        payload = {
            "model": self.config.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are MedGemma, a medical vision-language specialist. "
                        "Provide clinically grounded answers, cite key findings when possible, "
                        "and acknowledge uncertainty if information is insufficient."
                    ),
                },
                {"role": "user", "content": user_segments},
            ],
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
        }

        url = f"{self.config.base_url.rstrip('/')}/v1/chat/completions"

        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        try:
            logger.info(f"Sending payload to MedGemma: {json.dumps(payload, indent=2)}")
            response = self._session.post(
                url,
                json=payload,
                headers=headers if headers else None,
                timeout=self.config.timeout,
            )
            if response.status_code != 200:
                logger.error(f"MedGemma Error Response: {response.text}")
            response.raise_for_status()
        except requests.RequestException as exc:  # pragma: no cover - network failure
            logger.error("MedGemma request failed: %s", exc)
            raise RuntimeError(f"MedGemma request failed: {exc}") from exc

        return self._parse_response(response.json())

    def _parse_response(self, data: Dict) -> Dict:
        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("MedGemma returned no choices")

        choice = choices[0]
        answer_segments = []
        message_content = choice.get("message", {}).get("content", [])

        if isinstance(message_content, list):
            for segment in message_content:
                if isinstance(segment, dict) and segment.get("type") == "text":
                    answer_segments.append(segment.get("text", ""))
                elif isinstance(segment, str):
                    answer_segments.append(segment)
        elif isinstance(message_content, str):
            answer_segments.append(message_content)

        answer_text = "\n".join(
            segment.strip() for segment in answer_segments if isinstance(segment, str) and segment.strip()
        )
        if not answer_text:
            fallback = choice.get("message", {}).get("content", "")
            answer_text = fallback.strip() if isinstance(fallback, str) else str(fallback)

        return {
            "answer": answer_text,
            "raw_response": data,
            "model": choice.get("model") or data.get("model", self.config.model_name),
            "usage": data.get("usage", {}),
        }

    def answer_question(
        self,
        image_bytes: bytes,
        question: str,
        *,
        mime_type: str = "image/png",
        context: Optional[str] = None,
    ) -> Dict:
        """Send image-question pair to MedGemma and return the model output."""

        if not image_bytes:
            raise ValueError("Image payload is empty")

        image_payload = self._encode_image(image_bytes, mime_type)

        user_segments: List[Dict] = []
        if context:
            user_segments.append({"type": "text", "text": f"Context:\n{context}\n"})

        user_segments.extend(
            [
                {"type": "image_url", "image_url": {"url": image_payload}},
                {"type": "text", "text": question},
            ]
        )

        return self._chat_completion(user_segments)

    def generate_text_response(
        self,
        prompt: str,
        *,
        context: Optional[str] = None,
    ) -> Dict:
        """Generate a pure-text response from MedGemma without an image payload."""

        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Prompt is required for text generation")

        user_segments: List[Dict] = []
        if context:
            user_segments.append({"type": "text", "text": f"Context:\n{context}\n"})

        user_segments.append({"type": "text", "text": prompt})

        return self._chat_completion(user_segments)

    async def answer_question_async(
        self,
        image_bytes: bytes,
        question: str,
        *,
        mime_type: str = "image/png",
        context: Optional[str] = None,
    ) -> Dict:
        """Async helper for compatibility with async Flask views."""

        loop = asyncio.get_running_loop()
        bound_call = partial(
            self.answer_question,
            image_bytes,
            question,
            mime_type=mime_type,
            context=context,
        )
        # run_in_executor only supports positional forwarding, so wrap keywords via partial
        return await loop.run_in_executor(None, bound_call)

    async def generate_text_response_async(
        self,
        prompt: str,
        *,
        context: Optional[str] = None,
    ) -> Dict:
        """Async helper for MedGemma text-only generations."""

        loop = asyncio.get_running_loop()
        bound_call = partial(self.generate_text_response, prompt, context=context)
        return await loop.run_in_executor(None, bound_call)

    async def classify_clinical_intent(self, query: str) -> str:
        """
        Acts as the 'Attending Triage': Determines if a specific clinical protocol is needed.
        """
        prompt = f"""
        You are a Senior Medical Officer performing triage.
        Patient Query: "{query}"

        Determine if this case requires activating specific clinical protocols.
        
        Options:
        - CHEST_PAIN: Acute chest pain, angina, possible MI.
        - GENERAL: Routine questions, general advice, unknown conditions.

        Return ONLY the option name (CHEST_PAIN or GENERAL). Do not explain.
        """
        
        # We use a very low temperature for classification stability
        response_data = await self.generate_text_response_async(prompt)
        response_text = response_data.get('answer', '').upper()
        
        if "CHEST_PAIN" in response_text:
            return "CHEST_PAIN"
        return "GENERAL"


# ═══════════════════════════════════════════════════════════════════════════
# Local VLM via Transformers (no vLLM required)
# Supports: MedGemma, BLIP-2, LLaVA, Qwen2-VL, Florence-2, etc.
# ═══════════════════════════════════════════════════════════════════════════

# Auto-class mapping: try each in order until one works for the model
_VLM_AUTO_CLASSES = [
    "AutoModelForImageTextToText",   # MedGemma, newer models
    "AutoModelForVision2Seq",        # BLIP-2, Florence-2
    "LlavaForConditionalGeneration", # LLaVA family
    "AutoModelForCausalLM",          # Qwen2-VL, fallback
]


class LocalMedGemmaVQA:
    """Load any VLM locally with transformers – same async API as MedGemmaVQAClient.

    Supports multiple model families:
      - google/medgemma-4b-it  (gated, needs HF access)
      - Salesforce/blip2-opt-2.7b  (open, ~6GB, good VQA)
      - llava-hf/llava-1.5-7b-hf  (open, ~14GB)
      - Qwen/Qwen2-VL-2B-Instruct (open, ~4GB)
      - microsoft/Florence-2-base  (open, ~0.5GB, fast)

    Usage:
        client = LocalMedGemmaVQA("Salesforce/blip2-opt-2.7b")
        resp = await client.answer_question_async(image_bytes, question)
        print(resp["answer"])
    """

    def __init__(
        self,
        model_path: str = "google/medgemma-4b-it",
        device: Optional[str] = None,
        torch_dtype: Optional[str] = "float16",
        max_new_tokens: int = 256,
    ) -> None:
        import torch

        self.max_new_tokens = max_new_tokens
        self.model_path = model_path

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        self.dtype = dtype_map.get(torch_dtype, torch.float16)

        # Detect model family and load accordingly
        self._model_family = self._detect_and_load(model_path)
        logger.info(f"VLM loaded: {model_path} (family={self._model_family}, device={device})")

    def _detect_and_load(self, model_path: str) -> str:
        """Auto-detect model architecture and load with the right class."""
        import torch
        from transformers import AutoProcessor, AutoTokenizer

        path_lower = model_path.lower()

        # ── BLIP-2 ──
        if "blip2" in path_lower or "blip-2" in path_lower:
            return self._load_blip2(model_path)

        # ── Florence-2 ──
        if "florence" in path_lower:
            return self._load_florence(model_path)

        # ── Generic: try AutoProcessor + auto model classes ──
        return self._load_generic(model_path)

    def _load_blip2(self, model_path: str) -> str:
        import torch
        from transformers import Blip2Processor, Blip2ForConditionalGeneration

        logger.info(f"Loading BLIP-2 from {model_path}")
        self.processor = Blip2Processor.from_pretrained(model_path)
        self.model = Blip2ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map=self.device if self.device != "cpu" else None,
        )
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        return "blip2"

    def _load_florence(self, model_path: str) -> str:
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM

        logger.info(f"Loading Florence-2 from {model_path}")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            device_map=self.device if self.device != "cpu" else None,
            trust_remote_code=True,
        )
        if self.device == "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()
        return "florence"

    def _load_generic(self, model_path: str) -> str:
        """Try multiple auto-classes until one works (MedGemma, LLaVA, Qwen2-VL, etc.)."""
        import torch
        import transformers
        from transformers import AutoProcessor

        logger.info(f"Loading VLM (generic) from {model_path}")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        last_err = None
        for cls_name in _VLM_AUTO_CLASSES:
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            try:
                self.model = cls.from_pretrained(
                    model_path,
                    torch_dtype=self.dtype,
                    device_map=self.device if self.device != "cpu" else None,
                    trust_remote_code=True,
                )
                if self.device == "cpu":
                    self.model = self.model.to(self.device)
                self.model.eval()
                logger.info(f"  Loaded with {cls_name}")
                return cls_name
            except Exception as e:
                last_err = e
                logger.debug(f"  {cls_name} failed: {e}")
                continue

        raise RuntimeError(
            f"Could not load {model_path} with any auto-class. Last error: {last_err}"
        )

    # ── Generation ──────────────────────────────────────────────────────

    def _generate(self, image, question: str) -> str:
        """Synchronous image+text generation, dispatches by model family."""
        import torch

        if self._model_family == "blip2":
            return self._generate_blip2(image, question)
        elif self._model_family == "florence":
            return self._generate_florence(image, question)
        else:
            return self._generate_generic(image, question)

    def _generate_blip2(self, image, question: str) -> str:
        import torch

        inputs = self.processor(images=image, text=question, return_tensors="pt").to(
            self.model.device, dtype=self.dtype
        )
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens
            )
        answer = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        return answer

    def _generate_florence(self, image, question: str) -> str:
        import torch

        inputs = self.processor(
            text=f"<VQA>{question}", images=image, return_tensors="pt"
        ).to(self.model.device, dtype=self.dtype)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens
            )
        answer = self.processor.decode(output_ids[0], skip_special_tokens=True).strip()
        # Florence sometimes echoes the task token
        if answer.startswith("<VQA>"):
            answer = answer[5:].strip()
        return answer

    def _generate_generic(self, image, question: str) -> str:
        """MedGemma / LLaVA / Qwen2-VL style chat-template generation."""
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

        try:
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # Fallback for processors that don't support chat_template with images
            prompt = question

        inputs = self.processor(
            text=prompt, images=image, return_tensors="pt",
        ).to(self.model.device, dtype=self.dtype)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        generated = output_ids[0][input_len:]
        answer = self.processor.decode(generated, skip_special_tokens=True).strip()
        return answer

    # ── Public API (same as MedGemmaVQAClient) ──────────────────────────

    def answer_question(
        self,
        image_bytes: bytes,
        question: str,
        *,
        mime_type: str = "image/png",
        context: Optional[str] = None,
    ) -> Dict:
        from PIL import Image as PILImage

        image = PILImage.open(io.BytesIO(image_bytes)).convert("RGB")

        full_prompt = ""
        if context:
            full_prompt += f"Context:\n{context}\n\n"
        full_prompt += question

        answer = self._generate(image, full_prompt)
        return {"answer": answer, "model": f"local-vlm-{self._model_family}"}

    async def answer_question_async(
        self,
        image_bytes: bytes,
        question: str,
        *,
        mime_type: str = "image/png",
        context: Optional[str] = None,
    ) -> Dict:
        loop = asyncio.get_running_loop()
        bound_call = partial(
            self.answer_question, image_bytes, question,
            mime_type=mime_type, context=context,
        )
        return await loop.run_in_executor(None, bound_call)

    def generate_text_response(self, prompt: str, *, context: Optional[str] = None) -> Dict:
        """Text-only generation (no image)."""
        import torch

        full_prompt = ""
        if context:
            full_prompt += f"Context:\n{context}\n\n"
        full_prompt += prompt

        messages = [{"role": "user", "content": [{"type": "text", "text": full_prompt}]}]
        try:
            chat_prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            chat_prompt = full_prompt

        inputs = self.processor(text=chat_prompt, return_tensors="pt").to(
            self.model.device, dtype=self.dtype
        )
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        input_len = inputs["input_ids"].shape[1]
        generated = output_ids[0][input_len:]
        answer = self.processor.decode(generated, skip_special_tokens=True).strip()
        return {"answer": answer, "model": f"local-vlm-{self._model_family}"}

    async def generate_text_response_async(self, prompt: str, *, context: Optional[str] = None) -> Dict:
        loop = asyncio.get_running_loop()
        bound_call = partial(self.generate_text_response, prompt, context=context)
        return await loop.run_in_executor(None, bound_call)