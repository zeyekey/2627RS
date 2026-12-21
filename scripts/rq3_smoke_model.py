"""Load the configured Hugging Face model and try three synthetic catalogue items."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.explain.evidence import ArticleEvidence
from src.explain.generator import LLMGenerator
from src.explain.hf_client import load_hf_client


def _load_config(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is needed to read the model config; install requirements-rq3.txt") from exc
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("model config must contain a YAML mapping")
    return config


def _synthetic_items() -> list[ArticleEvidence]:
    return [
        ArticleEvidence(910001, "Dress", None, "Black", None, "Solid", "Ladies", None, None, "A black dress."),
        ArticleEvidence(910002, "Blouse", None, "Blue", None, "Striped", "Ladies", None, None, "A blue striped blouse."),
        ArticleEvidence(910003, "Skirt", None, "Red", None, "Floral", "Ladies", None, None, "A red floral skirt."),
    ]


def smoke_test(config_path: str | Path) -> dict[str, Any]:
    """Generate on synthetic rows and return timing plus peak GPU-memory details."""
    config = _load_config(config_path)
    client = load_hf_client(config)
    generator = LLMGenerator(
        client=client,
        prompt_template_path=_ROOT / "configs" / "rq3_prompt.txt",
        model_name=str(config["model_id"]),
        temperature=float(config.get("temperature", 0.0)),
        seed=int(config.get("seed", 42)),
        max_tokens=int(config.get("max_new_tokens", 160)),
    )
    torch = client.torch
    cuda = getattr(torch, "cuda", None)
    gpu_available = bool(cuda is not None and cuda.is_available())
    devices: list[int] = []
    if gpu_available:
        cuda.synchronize()
        device_count = int(cuda.device_count()) if callable(getattr(cuda, "device_count", None)) else 1
        devices = list(range(device_count))
        for device in devices:
            cuda.reset_peak_memory_stats(device)
    before_bytes = {device: int(cuda.memory_allocated(device)) for device in devices} if gpu_available else {}

    outputs: list[dict[str, Any]] = []
    started = time.perf_counter()
    for evidence in _synthetic_items():
        item_started = time.perf_counter()
        text = generator.generate(evidence)
        outputs.append(
            {
                "article_id": evidence.article_id,
                "text": text,
                "seconds": time.perf_counter() - item_started,
            }
        )
    if gpu_available:
        cuda.synchronize()
        peak_bytes = sum(
            max(0, int(cuda.max_memory_allocated(device)) - before_bytes[device])
            for device in devices
        )
    else:
        peak_bytes = None
    elapsed = time.perf_counter() - started
    if client.failures:
        raise RuntimeError(f"model smoke test reported generation failures: {client.failures}")
    if any(not row["text"] for row in outputs):
        raise RuntimeError("model smoke test returned an empty explanation")
    return {
        "model_id": client.model_id,
        "revision": client.revision,
        "outputs": outputs,
        "elapsed_seconds": elapsed,
        "gpu_memory_peak_delta_bytes": peak_bytes,
        "gpu_available": gpu_available,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", default=str(_ROOT / "configs" / "rq3_model.yaml"))
    args = parser.parse_args(argv)
    try:
        result = smoke_test(args.model_config)
    except Exception as exc:
        parser.exit(1, f"RQ3 model smoke test failed: {exc}\n")
    for row in result["outputs"]:
        print(f"article_id={row['article_id']} seconds={row['seconds']:.3f}")
        print(row["text"])
    gpu_memory = result["gpu_memory_peak_delta_bytes"]
    print(f"elapsed_seconds={result['elapsed_seconds']:.3f}")
    print(f"gpu_memory_peak_delta_bytes={gpu_memory if gpu_memory is not None else 'unavailable'}")
    print(f"model_id={result['model_id']} revision={result['revision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
