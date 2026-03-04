import requests
import logging

logger = logging.getLogger(__name__)

class OllamaLLMInterface:
    """Interface to Ollama local LLM"""
    
    def __init__(self, model_name: str = "qwen3:1.7b", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate response using Ollama"""
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": kwargs.get("temperature", 0.7),
                        "num_predict": kwargs.get("max_tokens", 512)
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()["response"]
            else:
                logger.error(f"Ollama API error: {response.status_code} - {response.text}")
                return "Error: Unable to generate response"
                
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            return "Error: Model unavailable"
    
    def calculate_logprob(self, response: str, prompt: str) -> float:
        """Calculate log probability (mock implementation)"""
        # In practice, this would require access to model's internal states
        # For now, return a reasonable mock value based on response length
        return -len(response) * 0.1  # Longer responses get lower probability


class TransformersLLMInterface:
    """Direct HuggingFace Transformers LLM inference — no Ollama needed.

    Loads a causal-LM checkpoint once and serves ``generate()`` calls
    that are API-compatible with ``OllamaLLMInterface``.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        dtype: str = "auto",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_path  # keep same attr name as Ollama interface

        logger.info(f"[TransformersLLM] Loading tokenizer from {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Resolve dtype
        if dtype == "auto":
            load_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        else:
            load_dtype = getattr(torch, dtype, torch.float32)

        logger.info(f"[TransformersLLM] Loading model (dtype={load_dtype}) ...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=load_dtype,
            device_map=device,
        )
        self.model.eval()
        self._device = next(self.model.parameters()).device
        logger.info(f"[TransformersLLM] Model ready on {self._device}")

    # ------------------------------------------------------------------ #
    #  Public API  (same signature as OllamaLLMInterface)
    # ------------------------------------------------------------------ #
    async def generate(self, prompt: str, **kwargs) -> str:
        """Async wrapper — runs the blocking generate in a thread executor."""
        import asyncio

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, self._generate_sync, prompt, kwargs
        )

    def calculate_logprob(self, response: str, prompt: str) -> float:
        return -len(response) * 0.1

    # ------------------------------------------------------------------ #
    #  Internal
    # ------------------------------------------------------------------ #
    def _generate_sync(self, prompt: str, kwargs: dict) -> str:
        import torch

        max_new = kwargs.get("max_tokens", 512)
        temperature = kwargs.get("temperature", 0.7)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        gen_cfg = {
            "max_new_tokens": max_new,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.01:
            gen_cfg["do_sample"] = True
            gen_cfg["temperature"] = temperature
            gen_cfg["top_p"] = 0.95
        else:
            gen_cfg["do_sample"] = False

        with torch.no_grad():
            out = self.model.generate(**inputs, **gen_cfg)

        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        # Strip Qwen3 <think>...</think> reasoning wrapper
        import re as _re
        text = _re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
        return text


def create_llm_interface(
    backend: str = "ollama",
    model_name: str = "qwen3:1.7b",
    base_url: str = "http://localhost:11434",
    hf_model_path: str = None,
    device: str = "auto",
    dtype: str = "auto",
):
    """Factory: create the appropriate LLM interface."""
    if backend == "transformers":
        path = hf_model_path or model_name
        return TransformersLLMInterface(path, device=device, dtype=dtype)
    return OllamaLLMInterface(model_name=model_name, base_url=base_url)
