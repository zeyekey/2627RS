"""Lazy Hugging Face text-generation client for the local RQ3 model."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np


def strip_thinking_blocks(text: str) -> str:
    """Remove Qwen-style hidden reasoning blocks from decoded output."""
    without_blocks = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return without_blocks.strip()


def _seed_runtime(torch: Any, seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    cuda = getattr(torch, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        cuda.manual_seed_all(seed)


class HuggingFaceClient:
    """Callable greedy decoder around an already loaded tokenizer and model."""

    def __init__(
        self,
        *,
        model_id: str,
        revision: str | None,
        tokenizer: Any,
        model: Any,
        torch: Any,
        max_new_tokens: int = 160,
        enable_thinking: bool = False,
    ) -> None:
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.model_id = model_id
        self.revision = revision
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.failures: list[dict[str, Any]] = []
        self.calls = 0

    def _generate_once(self, prompt: str) -> tuple[str, int]:
        messages = [{"role": "user", "content": prompt}]
        chat_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        inputs = self.tokenizer(chat_text, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None and callable(getattr(inputs, "to", None)):
            inputs = inputs.to(device)
        input_length = int(inputs["input_ids"].shape[-1])
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=getattr(self.tokenizer, "eos_token_id", None),
            )
        new_token_ids = generated[0][input_length:]
        decoded = self.tokenizer.decode(new_token_ids, skip_special_tokens=True)
        return decoded, len(new_token_ids)

    def __call__(self, prompt: str) -> str:
        """Generate once, retry one empty answer, and record output issues only."""
        self.calls += 1
        for attempt in range(1, 3):
            decoded, generated_tokens = self._generate_once(prompt)
            text = strip_thinking_blocks(decoded)
            if generated_tokens >= self.max_new_tokens:
                self.failures.append(
                    {
                        "call": self.calls,
                        "kind": "max_new_tokens_reached",
                        "attempt": attempt,
                        "generated_tokens": generated_tokens,
                        "recovered": bool(text),
                    }
                )
            if text:
                if attempt > 1:
                    self.failures.append(
                        {"call": self.calls, "kind": "empty_output_retry", "attempt": 1, "recovered": True}
                    )
                return text
            self.failures.append(
                {
                    "call": self.calls,
                    "kind": "empty_output",
                    "attempt": attempt,
                    "recovered": False,
                }
            )
        return ""


def load_hf_client(config: Mapping[str, Any]) -> HuggingFaceClient:
    """Load a configured model lazily and fail with a clear id-specific message."""
    model_id = config.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model config must set a non-empty model_id")
    revision = config.get("revision")
    if revision is not None and (not isinstance(revision, str) or not revision.strip()):
        raise ValueError("revision must be a non-empty commit hash or null")
    dtype_name = str(config.get("dtype", "float16"))
    quantisation = str(config.get("quantisation", "none")).lower()
    quantisation = {"none": "none", "8bit": "8bit", "4bit": "4bit"}.get(quantisation, "invalid")
    if quantisation == "invalid":
        raise ValueError("quantisation must be one of: none, 8bit, 4bit")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face generation needs torch and transformers; install requirements-rq3.txt"
        ) from exc

    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise ValueError(f"unsupported torch dtype in model config: {dtype_name}")
    _seed_runtime(torch, int(config.get("seed", 42)))

    revision_kwargs = {"revision": revision} if revision is not None else {}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **revision_kwargs)
        model_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "device_map": str(config.get("device_map", "auto")),
            **revision_kwargs,
        }
        if quantisation != "none":
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as exc:
                raise RuntimeError(
                    f"quantisation={quantisation} requires bitsandbytes and a compatible Transformers build"
                ) from exc
            quantisation_kwargs: dict[str, Any] = {"load_in_8bit": quantisation == "8bit"}
            if quantisation == "4bit":
                quantisation_kwargs.update(
                    {"load_in_4bit": True, "bnb_4bit_compute_dtype": dtype}
                )
            model_kwargs["quantization_config"] = BitsAndBytesConfig(**quantisation_kwargs)
        model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        model.eval()
    except Exception as exc:
        raise RuntimeError(
            f"could not load configured Hugging Face model id {model_id!r}"
            + (f" at revision {revision!r}" if revision is not None else "")
            + f": {exc}"
        ) from exc

    return HuggingFaceClient(
        model_id=model_id,
        revision=revision,
        tokenizer=tokenizer,
        model=model,
        torch=torch,
        max_new_tokens=int(config.get("max_new_tokens", 160)),
        enable_thinking=bool(config.get("enable_thinking", False)),
    )
