"""Synthetic tests for RQ3 generators and prompt provenance; no network calls."""

from __future__ import annotations

import json
from dataclasses import fields
from hashlib import sha256
from pathlib import Path

import pytest

from src.eval.runlog import write_run_log
from src.explain.evidence import ArticleEvidence
from src.explain.generator import (
    LLMGenerator,
    PROMPT_FIELDS,
    ProviderAdapterStub,
    TemplateGenerator,
    build_prompt,
    prompt_sha256,
)


PROMPT_PATH = "configs/rq3_prompt.txt"


def evidence() -> ArticleEvidence:
    return ArticleEvidence(
        article_id=108775015,
        product_type_name="Allowed type value",
        product_group_name="EXTRA_GROUP_SENTINEL",
        colour_group_name="Allowed colour value",
        perceived_colour_value_name="EXTRA_COLOUR_SENTINEL",
        graphical_appearance_name="Allowed pattern value",
        department_name="Allowed department value",
        section_name="EXTRA_SECTION_SENTINEL",
        garment_group_name="EXTRA_GARMENT_SENTINEL",
        detail_desc="Allowed description value",
    )


def test_prompt_uses_only_the_five_allowed_fields() -> None:
    prompt = build_prompt(evidence(), PROMPT_PATH)
    non_prompt_fields = {field.name for field in fields(evidence())} - set(PROMPT_FIELDS)

    assert all(field in prompt for field in PROMPT_FIELDS)
    assert all(field not in prompt for field in non_prompt_fields)
    assert "EXTRA_" not in prompt
    assert "108775015" not in prompt
    assert all(
        value in prompt
        for value in (
            "Allowed type value",
            "Allowed colour value",
            "Allowed pattern value",
            "Allowed department value",
            "Allowed description value",
        )
    )


def test_prompt_contains_required_generation_rules() -> None:
    prompt = build_prompt(evidence(), PROMPT_PATH).lower()
    for phrase in ("2 to 4", "fit", "comfort", "price", "occasion", "season", "quality", "repeat"):
        assert phrase in prompt


def test_llm_generator_uses_fake_client_and_exposes_log_fields(tmp_path) -> None:
    responses: list[str] = []

    def fake_client(prompt: str) -> str:
        assert "EXTRA_" not in prompt
        responses.append(prompt)
        return "A black dress with a solid appearance."

    generator = LLMGenerator(
        client=fake_client,
        prompt_template_path=PROMPT_PATH,
        model_name="injected-test-model",
        temperature=0.2,
        seed=42,
        max_tokens=128,
    )
    explanation = generator.generate(evidence())
    provenance = generator.provenance()

    assert explanation == "A black dress with a solid appearance."
    assert len(responses) == 1
    assert provenance == {
        "prompt_sha256": prompt_sha256(PROMPT_PATH),
        "model_name": "injected-test-model",
        "temperature": 0.2,
        "seed": 42,
        "max_tokens": 128,
    }

    run_path = tmp_path / "rq3_run.json"
    write_run_log(
        run_path,
        config={"generator": provenance},
        seed=42,
        metrics={},
        cwd=tmp_path,
    )
    logged = json.loads(run_path.read_text(encoding="utf-8"))
    assert logged["config"]["generator"] == provenance


def test_prompt_hash_matches_file_bytes() -> None:
    prompt_bytes = Path(PROMPT_PATH).read_bytes()
    assert prompt_sha256(PROMPT_PATH) == sha256(prompt_bytes).hexdigest()


def test_template_generator_is_deterministic_and_uses_only_allowed_values() -> None:
    generator = TemplateGenerator()
    first = generator.generate(evidence())
    second = generator.generate(evidence())

    assert first == second
    assert first.count(".") == 1
    assert "Allowed type value" in first
    assert "Allowed colour value" in first
    assert "Allowed pattern value" in first
    assert "Allowed department value" in first
    assert "Allowed description value" in first
    assert "EXTRA_" not in first


def test_provider_adapter_stub_requires_a_team_choice() -> None:
    with pytest.raises(NotImplementedError, match="No LLM provider adapter is selected"):
        ProviderAdapterStub()("prompt")
