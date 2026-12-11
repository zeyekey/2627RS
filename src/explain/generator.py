"""Build catalogue-grounded explanations with templates or an injected text client."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from src.explain.evidence import ArticleEvidence

PROMPT_FIELDS = (
    "product_type_name",
    "colour_group_name",
    "graphical_appearance_name",
    "department_name",
    "detail_desc",
)


class ExplanationGenerator(ABC):
    """Interface for generators that turn one article's evidence into text."""

    @abstractmethod
    def generate(self, evidence: ArticleEvidence) -> str:
        """Return an explanation based only on the supplied catalogue evidence."""


class TemplateGenerator(ExplanationGenerator):
    """Create a deterministic one-sentence catalogue summary without an LLM."""

    def generate(self, evidence: ArticleEvidence) -> str:
        values = _prompt_values(evidence)
        labels = {
            "product_type_name": "product type",
            "colour_group_name": "colour",
            "graphical_appearance_name": "appearance",
            "department_name": "department",
            "detail_desc": "description",
        }
        facts = [
            f"{labels[field]} {values[field]}"
            for field in PROMPT_FIELDS
            if values[field]
        ]
        if not facts:
            return "The catalogue attributes are unavailable."
        return "The catalogue lists " + "; ".join(facts) + "."


def build_prompt(evidence: ArticleEvidence, prompt_template_path: str | Path) -> str:
    """Fill the prompt template with only the five RQ3-approved evidence fields."""
    template = Path(prompt_template_path).read_text(encoding="utf-8")
    return template.format(**_prompt_values(evidence))


def prompt_sha256(prompt_template_path: str | Path) -> str:
    """Return the SHA-256 digest of the exact prompt file bytes."""
    return sha256(Path(prompt_template_path).read_bytes()).hexdigest()


def _prompt_values(evidence: ArticleEvidence) -> dict[str, str]:
    """Extract and normalize only fields allowed in the prompt and template."""
    return {
        field: (getattr(evidence, field) or "").strip()
        for field in PROMPT_FIELDS
    }


@dataclass
class LLMGenerator(ExplanationGenerator):
    """Call an injected prompt-to-text client and expose its run provenance."""

    client: Callable[[str], str]
    prompt_template_path: str | Path
    model_name: str
    temperature: float
    seed: int
    max_tokens: int

    def generate(self, evidence: ArticleEvidence) -> str:
        """Build the restricted prompt and return the injected client's text."""
        response = self.client(build_prompt(evidence, self.prompt_template_path))
        if not isinstance(response, str):
            raise TypeError("the injected explanation client must return str")
        return response

    def provenance(self) -> dict[str, str | float | int]:
        """Return fields a run logger should record for this prompt and model call."""
        return {
            "prompt_sha256": prompt_sha256(self.prompt_template_path),
            "model_name": self.model_name,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
        }


class ProviderAdapterStub:
    """Placeholder until the team chooses an LLM provider and model."""

    def __call__(self, prompt: str) -> str:
        """Reject use until a provider-specific prompt client is selected."""
        raise NotImplementedError(
            "No LLM provider adapter is selected yet; inject a provider client after team approval."
        )
