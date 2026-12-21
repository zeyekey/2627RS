"""Generate, verify, audit-sample, and log RQ3 catalogue explanations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data.split import load_split_config
from src.eval.rq3 import verifier_judged_shares
from src.eval.runlog import write_run_log
from src.explain.audit import build_audit_rows, write_audit_template
from src.explain.claims import split_claims
from src.explain.evidence import ArticleEvidence, load_evidence_table
from src.explain.generator import LLMGenerator, PROMPT_FIELDS, TemplateGenerator
from src.explain.sample import read_period_transactions, sample_items
from src.explain.verifier import RuleBasedVerifier, verify_and_filter

_PROMPT_PATH = _ROOT / "configs" / "rq3_prompt.txt"
_SYNONYMS_PATH = _ROOT / "configs" / "rq3_synonyms.yaml"
_MODEL_CONFIG_PATH = _ROOT / "configs" / "rq3_model.yaml"
_FINAL_FROZEN_PATHS = (
    "configs/rq3_prompt.txt",
    "configs/rq3_model.yaml",
    "configs/rq3_synonyms.yaml",
    "src/explain",
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _package_versions() -> dict[str, str | None]:
    return {
        "python": platform.python_version(),
        "torch": _package_version("torch"),
        "transformers": _package_version("transformers"),
        "pandas": pd.__version__,
        "numpy": _package_version("numpy"),
    }


def _dirty_frozen_paths() -> list[str]:
    command = [
        "git",
        "-c",
        f"safe.directory={_ROOT}",
        "status",
        "--porcelain",
        "--untracked-files=normal",
        "--",
        *_FINAL_FROZEN_PATHS,
    ]
    try:
        result = subprocess.run(
            command,
            cwd=_ROOT,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("could not check frozen RQ3 files with git status") from exc
    return [line[3:].strip() for line in result.stdout.splitlines() if line.strip()]


def _check_period_flags(period: str, final: bool) -> None:
    if period == "test" and not final:
        raise PermissionError("test-period access requires --final")
    if final and period != "test":
        raise ValueError("--final is only valid with --period test")


def _check_final_freeze(allow_dirty: bool) -> tuple[list[str], bool]:
    dirty_paths = _dirty_frozen_paths()
    if dirty_paths and not allow_dirty:
        joined = ", ".join(dirty_paths)
        raise RuntimeError(
            "final RQ3 run refused because frozen prompt/model/synonym/verifier files "
            f"have uncommitted changes: {joined}; commit them or pass --allow-dirty"
        )
    return dirty_paths, bool(dirty_paths and allow_dirty)


def _load_model_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"model config not found: {path}")
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is needed for HF model config; install the project requirements") from exc
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("model config must contain a YAML mapping")
    required = ("model_id", "revision", "dtype", "quantisation", "max_new_tokens", "seed")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"model config missing keys: {', '.join(missing)}")
    return config


def _file_generator(path: Path, evidence_table: dict[int, ArticleEvidence]) -> tuple[Any, dict[str, Any], None]:
    """Explanations written beforehand by an LLM outside this script, from the same prompt.

    ``path`` is a TSV ``index<TAB>article_id<TAB>text`` or ``index<TAB>text`` aligned with
    ``items.tsv``; each text is looked up by the prompt that ``build_prompt`` makes for its article."""
    from src.explain.generator import build_prompt, prompt_sha256

    items = Path(path).with_name("items.tsv")
    order = [int(line.split("\t")[1]) for line in items.read_text(encoding="utf-8").splitlines() if line]
    texts: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        idx, text = line.split("\t", 1)
        article_id = order[int(idx)]
        texts[build_prompt(evidence_table[article_id], _PROMPT_PATH)] = text.strip()

    def client(prompt: str) -> str:
        if prompt not in texts:
            raise KeyError("no pre-written explanation for this prompt")
        return texts[prompt]

    generator = LLMGenerator(client=client, prompt_template_path=_PROMPT_PATH, model_name="external-llm",
                             temperature=0.0, seed=0, max_tokens=0)
    return generator, {"generator": "file", "explanations_file": str(path), "n_texts": len(texts),
                       "prompt_sha256": prompt_sha256(_PROMPT_PATH)}, None


def _build_generator(generator_name: str, model_config_path: Path) -> tuple[Any, dict[str, Any], Any | None]:
    if generator_name == "template":
        return TemplateGenerator(), {
            "generator": "template",
            "model_id": None,
            "model_revision": None,
            "dtype": None,
            "quantisation": "none",
            "temperature": 0.0,
            "max_new_tokens": 0,
        }, None

    model_config = _load_model_config(model_config_path)
    from src.explain.hf_client import load_hf_client

    client = load_hf_client(model_config)
    generator = LLMGenerator(
        client=client,
        prompt_template_path=_PROMPT_PATH,
        model_name=str(model_config["model_id"]),
        temperature=float(model_config.get("temperature", 0.0)),
        seed=int(model_config["seed"]),
        max_tokens=int(model_config["max_new_tokens"]),
    )
    provenance = {
        "generator": "hf",
        "model_id": model_config["model_id"],
        "model_revision": model_config.get("revision"),
        "dtype": model_config["dtype"],
        "quantisation": model_config["quantisation"],
        "temperature": float(model_config.get("temperature", 0.0)),
        "max_new_tokens": int(model_config["max_new_tokens"]),
        "enable_thinking": bool(model_config.get("enable_thinking", False)),
    }
    return generator, provenance, client


def _synthetic_catalogue() -> dict[int, ArticleEvidence]:
    rows = (
        ArticleEvidence(1001, "Dress", None, "Black", None, "Solid", "Ladies", None, None, "A black dress."),
        ArticleEvidence(1002, "Blouse", None, "Blue", None, "Striped", "Ladies", None, None, "A blue striped blouse."),
        ArticleEvidence(1003, "Skirt", None, "Red", None, "Floral", "Ladies", None, None, "A red floral skirt."),
    )
    return {row.article_id: row for row in rows}


def _text_after_filter(claim_texts: list[str]) -> str:
    if not claim_texts:
        return ""
    text = ". ".join(value.strip().rstrip(".!? ") for value in claim_texts if value.strip())
    return text + ("." if text and text[-1] not in ".!?" else "")


def _run_records(
    article_ids: list[int],
    evidence_table: dict[int, ArticleEvidence],
    generator: Any,
    verifier: RuleBasedVerifier,
    *,
    drop_not_checkable: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    explanations: list[dict[str, Any]] = []
    claim_rows: list[dict[str, Any]] = []
    audit_explanations: list[dict[str, Any]] = []
    for article_id in article_ids:
        if article_id not in evidence_table:
            raise ValueError(f"sampled article_id {article_id} is missing from articles.csv")
        evidence = evidence_table[article_id]
        explanation_id = f"article-{article_id}"
        text_before = generator.generate(evidence)
        claims = split_claims(text_before, explanation_id)
        kept, verdicts = verify_and_filter(
            claims,
            evidence,
            verifier=verifier,
            drop_not_checkable=drop_not_checkable,
        )
        verdict_by_id = {verdict.claim_id: verdict for verdict in verdicts}
        text_after = _text_after_filter([claim.text for claim in kept])
        explanations.append(
            {
                "explanation_id": explanation_id,
                "article_id": article_id,
                "text_before": text_before,
                "text_after": text_after,
                "n_claims": len(claims),
                "n_kept_claims": len(kept),
            }
        )
        audit_explanations.append({"explanation_id": explanation_id, "article_id": article_id})
        for claim in claims:
            verdict = verdict_by_id[claim.claim_id]
            claim_rows.append(
                {
                    "explanation_id": explanation_id,
                    "article_id": article_id,
                    "claim_id": claim.claim_id,
                    "claim_text": claim.text,
                    "verifier_verdict": verdict.verdict,
                    "checked_fields": json.dumps(verdict.checked_fields, ensure_ascii=False),
                    "reason": verdict.reason,
                    "kept": claim in kept,
                }
            )
    return explanations, claim_rows, audit_explanations


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _write_claims_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = (
        "explanation_id", "article_id", "claim_id", "claim_text",
        "verifier_verdict", "checked_fields", "reason", "kept",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run(
    args: argparse.Namespace,
    *,
    synthetic: bool = False,
) -> dict[str, Any]:
    _check_period_flags(args.period, args.final)
    dirty_paths: list[str] = []
    dirty_override = False
    if args.final:
        dirty_paths, dirty_override = _check_final_freeze(args.allow_dirty)
        if args.generator != "hf":
            raise ValueError("the final test-period run requires --generator hf")
        final_model_config = _load_model_config(Path(args.model_config))
        if not final_model_config.get("revision"):
            raise ValueError(
                "the final test-period run requires a pinned model revision in the model config"
            )

    if synthetic:
        evidence_table = _synthetic_catalogue()
        article_ids = sorted(evidence_table)
        generator = TemplateGenerator()
        generator_info = {
            "generator": "template",
            "model_id": None,
            "model_revision": None,
            "dtype": None,
            "quantisation": "none",
            "temperature": 0.0,
            "max_new_tokens": 0,
        }
        client = None
        actual_period = "synthetic"
    else:
        data_dir = Path(args.data)
        articles_path = data_dir / "articles.csv"
        transactions_path = data_dir / "transactions_train.csv"
        split_config = load_split_config(_ROOT / "configs" / "split_config.json")
        transactions = read_period_transactions(
            transactions_path,
            split_config,
            args.period,
            final=args.final,
        )
        article_ids = sample_items(
            transactions,
            args.period,
            args.n,
            args.seed,
            split_config=split_config,
            final=args.final,
            unit=args.unit,
        )
        evidence_table = load_evidence_table(articles_path)
        if args.generator == "file":
            if not args.explanations:
                raise SystemExit("--generator file requires --explanations")
            generator, generator_info, client = _file_generator(Path(args.explanations), evidence_table)
            generator_info["model_id"] = args.generator_label
        else:
            generator, generator_info, client = _build_generator(
                args.generator,
                Path(args.model_config),
            )
        actual_period = args.period

    verifier = RuleBasedVerifier(
        synonyms_path=_SYNONYMS_PATH,
        use_extra_fields=args.use_extra_fields,
    )
    explanations, claim_rows, audit_explanations = _run_records(
        article_ids,
        evidence_table,
        generator,
        verifier,
        drop_not_checkable=args.drop_not_checkable,
    )
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "explanations.jsonl", explanations)
    _write_claims_csv(output_dir / "claims.csv", claim_rows)
    audit_rows = build_audit_rows(
        audit_explanations,
        claim_rows,
        evidence_table,
        audit_n=args.audit_n,
        seed=42,
    )
    write_audit_template(output_dir / "audit_template.csv", audit_rows)

    verdict_counts = Counter(row["verifier_verdict"] for row in claim_rows)
    kept_rows = [row for row in claim_rows if row["kept"]]
    summary = {
        "period": actual_period,
        "counts": {
            "items": len(article_ids),
            "explanations": len(explanations),
            "claims": len(claim_rows),
            "kept_claims": len(kept_rows),
            "verdicts": dict(sorted(verdict_counts.items())),
            "audited_explanations": len({row["explanation_id"] for row in audit_rows}),
            "audited_claim_rows": len(audit_rows),
        },
        "verifier_judged": verifier_judged_shares(claim_rows),
        "notice": "Verifier-judged before/after shares are circular; human audit is required.",
    }
    (output_dir / "rq3_run.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    model_config = _load_model_config(Path(args.model_config)) if args.generator == "hf" and not synthetic else {}
    failures = getattr(client, "failures", []) if client is not None else []
    run_config = {
        "data": "synthetic" if synthetic else str(Path(args.data)),
        "period": actual_period,
        "final": args.final,
        "n_requested": args.n,
        "n_actual": len(article_ids),
        "seed": args.seed,
        "sampling_unit": args.unit,
        "generator": generator_info,
        "model_id": generator_info.get("model_id"),
        "model_revision": generator_info.get("model_revision"),
        "dtype": generator_info.get("dtype"),
        "quantisation": generator_info.get("quantisation"),
        "packages": _package_versions(),
        "prompt_sha256": _sha256(_PROMPT_PATH),
        "synonym_table_sha256": _sha256(_SYNONYMS_PATH),
        "use_extra_fields": args.use_extra_fields,
        "drop_not_checkable": args.drop_not_checkable,
        "protocol_note": args.note,
        "dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "dirty_override": dirty_override,
        "allow_dirty_override": dirty_override,
        "model_failures": failures,
        "model_config": model_config,
        "audit_n": args.audit_n,
    }
    write_run_log(
        output_dir / "runs" / "rq3_run.json",
        config=run_config,
        seed=args.seed,
        metrics={"counts": summary["counts"], "verifier_judged": summary["verifier_judged"]},
        cwd=_ROOT,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", help="local directory with articles.csv and transactions_train.csv")
    parser.add_argument("--out", default="outputs/rq3", help="local output directory")
    parser.add_argument("--period", choices=("validation", "test"), default="validation")
    parser.add_argument("--final", action="store_true", help="authorize the one final test-period run")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unit", choices=("article", "purchase"), default="article")
    parser.add_argument("--generator", choices=("template", "hf", "file"), default="template")
    parser.add_argument("--explanations", default=None, help="TSV of pre-written LLM explanations (--generator file)")
    parser.add_argument("--generator-label", default=None, help="model name recorded for --generator file")
    parser.add_argument("--model-config", default=str(_MODEL_CONFIG_PATH))
    parser.add_argument("--audit-n", type=int, default=50)
    parser.add_argument("--note", default="", help="free-text protocol_note; copied verbatim to the local run log")
    parser.add_argument("--allow-dirty", action="store_true", help="log and override the final frozen-file guard")
    parser.add_argument("--use-extra-fields", action="store_true", help="allow the four extra evidence fields (default off)")
    parser.add_argument("--drop-not-checkable", action="store_true", help="drop not_checkable claims (default keep)")
    parser.add_argument("--dry-run", action="store_true", help="run three synthetic items with TemplateGenerator and no data/model")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n < 1 or args.audit_n < 1:
        parser.error("--n and --audit-n must be positive")
    if args.dry_run and args.generator != "template":
        parser.error("--dry-run uses TemplateGenerator; omit --generator hf")
    if args.dry_run and (args.period != "validation" or args.final):
        parser.error("--dry-run is synthetic and only supports the default validation period")
    try:
        summary = _run(args, synthetic=args.dry_run)
    except (PermissionError, RuntimeError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"outputs written under {Path(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
