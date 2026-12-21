"""Fake-model tests for the lazy Hugging Face client."""

from __future__ import annotations

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest

from src.explain.hf_client import HuggingFaceClient, load_hf_client, strip_thinking_blocks


class _TokenRow(list):
    @property
    def shape(self):
        return (1, len(self))


class _Batch(dict):
    def to(self, device):
        self["device"] = device
        return self


class _FakeTokenizer:
    eos_token_id = 0

    def __init__(self, decoded: list[str] | None = None):
        self.decoded = list(decoded or ["A black dress."])
        self.chat_calls = []
        self.decoded_sequences = []

    def apply_chat_template(self, messages, **kwargs):
        self.chat_calls.append((messages, kwargs))
        return "formatted prompt"

    def __call__(self, text, return_tensors):
        assert text == "formatted prompt"
        return _Batch(input_ids=_TokenRow([10, 11]))

    def decode(self, token_ids, skip_special_tokens):
        self.decoded_sequences.append((list(token_ids), skip_special_tokens))
        return self.decoded.pop(0)


class _FakeModel:
    device = "cpu"

    def __init__(self):
        self.generate_kwargs = []

    def generate(self, **kwargs):
        self.generate_kwargs.append(kwargs)
        return [_TokenRow([10, 11, 20])]

    def eval(self):
        return self


class _FakeTorch(ModuleType):
    float16 = "float16"

    def __init__(self):
        super().__init__("torch")
        self.seed_values = []
        self.cuda = SimpleNamespace(is_available=lambda: False)

    def manual_seed(self, seed):
        self.seed_values.append(seed)

    def inference_mode(self):
        return contextlib.nullcontext()


def test_client_uses_non_thinking_chat_and_greedy_decoding() -> None:
    tokenizer = _FakeTokenizer(["<think>hidden</think> A black dress."])
    model = _FakeModel()
    client = HuggingFaceClient(
        model_id="fake/model",
        revision="abc123",
        tokenizer=tokenizer,
        model=model,
        torch=_FakeTorch(),
        max_new_tokens=10,
        enable_thinking=False,
    )

    assert client("catalogue facts") == "A black dress."
    messages, template_kwargs = tokenizer.chat_calls[0]
    assert messages == [{"role": "user", "content": "catalogue facts"}]
    assert template_kwargs["add_generation_prompt"] is True
    assert template_kwargs["enable_thinking"] is False
    assert model.generate_kwargs[0]["do_sample"] is False
    assert model.generate_kwargs[0]["max_new_tokens"] == 10


def test_client_retries_empty_output_once_and_records_recovery() -> None:
    tokenizer = _FakeTokenizer(["", "Recovered answer."])
    client = HuggingFaceClient(
        model_id="fake/model",
        revision=None,
        tokenizer=tokenizer,
        model=_FakeModel(),
        torch=_FakeTorch(),
        max_new_tokens=10,
    )

    assert client("facts") == "Recovered answer."
    assert len(tokenizer.chat_calls) == 2
    assert client.failures == [
        {"call": 1, "kind": "empty_output", "attempt": 1, "recovered": False},
        {"call": 1, "kind": "empty_output_retry", "attempt": 1, "recovered": True},
    ]


def test_strip_thinking_is_defensive_and_empty_remains_empty() -> None:
    assert strip_thinking_blocks(" before <think>private reasoning</think> after ") == "before  after"
    assert strip_thinking_blocks("<think>only hidden text</think>") == ""


def test_loader_lazily_uses_revision_dtype_device_map_and_seed(monkeypatch) -> None:
    torch = _FakeTorch()
    tokenizer = _FakeTokenizer()
    model = _FakeModel()
    calls = {"tokenizer": [], "model": []}

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["tokenizer"].append((model_id, kwargs))
            return tokenizer

    class AutoModel:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls["model"].append((model_id, kwargs))
            return model

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = AutoTokenizer
    transformers.AutoModelForCausalLM = AutoModel
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    client = load_hf_client(
        {
            "model_id": "fake/model",
            "revision": "deadbeef",
            "dtype": "float16",
            "quantisation": "none",
            "max_new_tokens": 160,
            "seed": 7,
            "device_map": "auto",
            "enable_thinking": False,
        }
    )

    assert client.model_id == "fake/model"
    assert calls["tokenizer"] == [("fake/model", {"revision": "deadbeef"})]
    assert calls["model"][0][1]["revision"] == "deadbeef"
    assert calls["model"][0][1]["torch_dtype"] == "float16"
    assert calls["model"][0][1]["device_map"] == "auto"
    assert torch.seed_values == [7]


def test_loader_reports_configured_model_id_when_loading_fails(monkeypatch) -> None:
    torch = _FakeTorch()

    class BrokenAutoTokenizer:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            raise OSError("offline")

    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = BrokenAutoTokenizer
    transformers.AutoModelForCausalLM = object()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    with pytest.raises(RuntimeError, match="configured Hugging Face model id 'fake/missing'"):
        load_hf_client(
            {
                "model_id": "fake/missing",
                "revision": None,
                "dtype": "float16",
                "quantisation": "none",
                "seed": 42,
            }
        )
