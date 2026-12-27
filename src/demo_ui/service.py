"""Connect the local demo to the existing RQ1, RQ2 and RQ3 components."""

from __future__ import annotations

from pathlib import Path
from importlib.util import find_spec
from typing import Any, Callable

import numpy as np
import pandas as pd
from PIL import Image

from src.demo_ui.catalogue import Catalogue, article_key
from src.explain.generator import TemplateGenerator
from src.explain.pipeline import explain_items
from src.explain.verifier import RuleBasedVerifier
from src.models.hybrid import cascade_rerank, weighted_rerank

Progress = Callable[[str], None]
N_CANDIDATES = 100  # visual matches that are re-ranked
K_SHOWN = 12  # length of each of the two lists


VECTOR_FILES = ("fashionclip_vectors_fp16.npy", "article_ids.npy", "has_image.npy")


def is_vector_folder(folder: Path) -> bool:
    """The H&M vector folder needs the FashionCLIP file, ids and image mask.

    ``manifest.json`` is optional: when it is there, the index checks the SHA-256 of each file.
    """
    return all((Path(folder) / name).is_file() for name in VECTOR_FILES)


def find_vectors(root: Path) -> Path | None:
    """First vector folder under ``root/data`` or the repository's parent, whatever it is called.

    The Drive download arrives as ``2627RS_hm_vectors``; the usual places are checked first.
    """
    preferred = (root / "data" / "hm_vectors", root / "data" / "hm_vectors" / "hm_vectors", root.parent / "hm_vectors")
    for folder in preferred:
        if is_vector_folder(folder):
            return folder
    # two levels under data/ (e.g. data/2627RS_hm_vectors/), one level next to the repository;
    # deeper levels are not searched, so the H&M images/ tree is never listed
    for pattern_base, depths in ((root / "data", (1, 2)), (root.parent, (1,))):
        if not pattern_base.is_dir():
            continue
        for depth in depths:
            for hit in sorted(pattern_base.glob("/".join(["*"] * depth) + "/fashionclip_vectors_fp16.npy")):
                if is_vector_folder(hit.parent):
                    return hit.parent
    return None


class SavedScores:
    """Personal scores of the demo profiles, exported from a fitted model (``run_rq2_v11.py``).

    The file holds article ids, anonymous profile names and one score per pair; no customer id.
    """

    def __init__(self, path: Path):
        with np.load(path) as data:
            self.name = str(data["model"])
            self._column = {int(a): i for i, a in enumerate(data["article_ids"])}
            self._scores = {str(p): row for p, row in zip(data["profiles"], data["scores"])}

    def score(self, users: list[str], article_ids: list[int]) -> dict[str, list[float]]:
        """Articles the model does not know go last."""
        columns = [self._column.get(int(a)) for a in article_ids]
        return {u: [-1e9 if c is None else float(self._scores[u][c]) for c in columns] for u in users}


class DemoService:
    """Lazily load expensive models; keep all user data on this computer."""

    def __init__(self, data: Path, vectors: Path | None, root: Path, *,
                 cache_file: Path | None = None, enable_llm: bool = True,
                 personal_scores: Path | None = None):
        self.data, self.vectors, self.root = data, vectors, root
        self.cache_file = cache_file
        self.enable_llm = enable_llm
        self._catalogue = None
        self._profiles = None
        self._personal = None
        self._saved = SavedScores(personal_scores) if personal_scores else None
        self._index = self._sample_index = self._encoder = self._detector = None
        self._generator = None

    @property
    def catalogue(self) -> Catalogue:
        if self._catalogue is None:
            self._catalogue = Catalogue(self.data, self.cache_file)
        return self._catalogue

    def status(self) -> dict[str, Any]:
        return {
            "articles": (self.data / "articles.csv").is_file(),
            "images": (self.data / "images").is_dir(),
            "transactions": (self.data / "transactions_train.csv").is_file(),
            "visual_dependencies": bool(find_spec("torch") and find_spec("transformers")),
            "llm_enabled": self.enable_llm,
            "vectors": bool(self.vectors and is_vector_folder(self.vectors)),
            "data_path": str(self.data),
        }

    def profiles(self) -> dict[str, str]:
        """Choose anonymous demo profiles using only pre-validation history."""
        if self._profiles is None:
            profiles = {"cold": "new-demo-profile"}
            path = self.data / "transactions_train.csv"
            if path.is_file():
                frame = pd.read_csv(path, usecols=["t_dat", "customer_id"], nrows=100_000,
                                    dtype={"customer_id": str}, encoding="utf-8")
                end = pd.Timestamp(self._train_end())
                frame = frame[pd.to_datetime(frame["t_dat"]) <= end]
                counts = frame["customer_id"].value_counts()
                if len(counts) > 0:
                    profiles["history_1"] = str(counts.index[0])
                if len(counts) > 1:
                    profiles["history_2"] = str(counts.index[1])
            self._profiles = profiles
        return self._profiles

    def _train_end(self) -> str:
        from src.data.split import load_split_config
        return load_split_config(self.root / "configs" / "split_config.json")["train_end"]

    def _personal_model(self, progress: Progress):
        if self._personal is None:
            from src.data.split import load_split_config
            from src.data.transactions import load_demo_frame
            from src.models.repurchase import RepurchaseRecommender

            profiles = self.profiles()
            split = load_split_config(self.root / "configs" / "split_config.json")
            progress("Loading pre-validation purchase history. This can take a few minutes.")
            frame = load_demo_frame(self.data / "transactions_train.csv", split,
                                    list(profiles.values()), recent_days=7,
                                    chunksize=100_000, progress=progress)
            self._personal = RepurchaseRecommender(window_days=7).fit(frame)
        return self._personal

    def _visual(self, image: Image.Image, detect: bool, progress: Progress, *, sample: bool):
        from src.retrieval.candidates import CatalogueIndex, photo_to_candidates
        from src.retrieval.detect import GroundingDinoDetector, load_detector_config
        from src.retrieval.embed import FrozenImageEncoder

        if not sample and not self.status()["vectors"]:
            raise ValueError("FashionCLIP vectors are missing. Set --vectors to the hm_vectors folder.")
        if not sample and self._index is None:
            progress("Loading catalogue vectors and FashionCLIP. First use may download model weights.")
            from src.demo_ui.vector_index import MemoryMappedIndex
            self._index = MemoryMappedIndex(self.vectors)
        if self._encoder is None:
            progress("Loading FashionCLIP. First use may download model weights.")
            self._encoder = FrozenImageEncoder("fashionclip")
        if sample and self._sample_index is None:
            import numpy as np
            keys, vectors = [], []
            pool = sorted(self.catalogue.pool[:32])
            for start in range(0, len(pool), 4):
                batch_keys, images = [], []
                for key in pool[start:start + 4]:
                    try:
                        with Image.open(self.catalogue.image_path(key)) as source:
                            images.append(source.convert("RGB"))
                            batch_keys.append(key)
                    except OSError:
                        continue
                if images:
                    vectors.append(self._encoder.embed_images(images, batch_size=4))
                    keys.extend(int(key) for key in batch_keys)
                progress(f"Building the FashionCLIP sample index: {min(start + 4, len(pool))}/{len(pool)}.")
            if not vectors:
                raise ValueError("No readable catalogue images found.")
            self._sample_index = CatalogueIndex(
                encoder="fashionclip", article_ids=np.asarray(keys, dtype="int64"),
                vectors=np.concatenate(vectors).astype("float32"),
                source={"n_indexed": len(keys), "model_id": self._encoder.model_id},
            )
        config = load_detector_config() if detect else None
        if detect and self._detector is None:
            progress("Loading the garment detector.")
            self._detector = GroundingDinoDetector(config)
        progress("Searching the FashionCLIP catalogue sample." if sample else "Searching the full FashionCLIP catalogue.")
        result = photo_to_candidates(image, index=self._sample_index if sample else self._index, encoder=self._encoder,
                                     detector=self._detector if detect else None,
                                     detector_config=config, k=N_CANDIDATES + 1)  # + the sample itself
        return result["candidates"], result["crops"]

    def _explanation_generator(self, use_hf: bool, progress: Progress):
        if not use_hf:
            return TemplateGenerator()
        if not self.enable_llm:
            raise ValueError("Language-model generation is disabled.")
        if self._generator is None:
            import yaml
            from src.explain.generator import LLMGenerator
            from src.explain.hf_client import load_hf_client

            progress("Loading the configured language model. CPU generation may take a long time.")
            config = yaml.safe_load((self.root / "configs" / "rq3_model.yaml").read_text(encoding="utf-8"))
            client = load_hf_client(config)
            self._generator = LLMGenerator(
                client=client, prompt_template_path=self.root / "configs" / "rq3_prompt.txt",
                model_name=config["model_id"], temperature=float(config.get("temperature", 0)),
                seed=int(config["seed"]), max_tokens=int(config["max_new_tokens"]),
            )
        return self._generator

    def search(self, image: Image.Image, options: dict, progress: Progress) -> dict:
        catalogue = self.catalogue
        mode = options.get("visual", "preview")
        profile = options.get("profile", "visual")
        ranking = options.get("ranking", "cascade")
        alpha = float(options.get("alpha", 0.5))
        if mode not in {"preview", "fashionclip_sample", "fashionclip"} or ranking not in {"cascade", "weighted"}:
            raise ValueError("Invalid search mode")
        if not 0 <= alpha <= 1:
            raise ValueError("Visual weight must be between 0 and 1")
        if profile not in {"visual", "cold", "history_1", "history_2"}:
            raise ValueError("Invalid demo profile")
        if mode == "preview":
            progress("Building or searching the local colour-preview index.")
            candidates = catalogue.preview_search(image, N_CANDIDATES + 1, progress)
            crops = []
        else:
            candidates, crops = self._visual(image, bool(options.get("detect", True)), progress,
                                              sample=mode == "fashionclip_sample")
        source_id = options.get("source_id")
        candidates = [
            {**row, "rank": rank}
            for rank, row in enumerate(
                (r for r in candidates if article_key(r["article_id"]) in catalogue.rows
                 and article_key(r["article_id"]) != source_id), 1
            )
        ]
        candidates = candidates[:N_CANDIDATES]
        if not candidates:
            raise ValueError("No matching catalogue articles were found")
        closest: list[dict] = []
        if profile != "visual":
            profiles = self.profiles()
            if profile not in profiles or not self.status()["transactions"]:
                raise ValueError("Purchase data for this demo profile is unavailable")
            ids = [int(row["article_id"]) for row in candidates]
            if profile == "cold":  # switching hybrid: no fit-window purchase, so the visual order stays
                scores = []
            elif self._saved:
                scores = self._saved.score([profile], ids)[profile]
            else:
                scores = self._personal_model(progress).score([profiles[profile]], ids)[profiles[profile]]
            if profile == "cold":
                ranked = candidates[:K_SHOWN]
            else:  # mixed hybrid: the personal list, and beside it the closest articles it does not show
                lists = (weighted_rerank(candidates, scores, k=K_SHOWN, alpha=alpha) if ranking == "weighted"
                         else cascade_rerank(candidates, scores, k=K_SHOWN))
                ranked = lists["shown"]
                closest = [{**row, "rank": row["visual_rank"]} for row in lists["visual_side"][:K_SHOWN]]
        else:
            ranked = candidates[:K_SHOWN]
        progress("Checking product explanations against catalogue attributes.")
        generator = self._explanation_generator(bool(options.get("hf", False)), progress)
        rows = ranked + closest
        keys = [article_key(row["article_id"]) for row in rows]
        evidence = {int(key): catalogue.evidence(key) for key in keys}
        explanations = []
        verifier = RuleBasedVerifier()
        for number, key in enumerate(keys, 1):
            progress(f"Checking explanation {number}/{len(keys)}.")
            explanations.extend(explain_items([int(key)], evidence, generator, verifier))
        items = []
        for row, key, explanation in zip(rows, keys, explanations):
            claims = {claim["claim_id"]: claim["text"] for claim in explanation["claims"]}
            verdicts = explanation["verdicts"]
            supported = [claims[v["claim_id"]] for v in verdicts
                         if v["verdict"] == "supported" and len(claims[v["claim_id"]]) <= 160][:2]
            items.append({
                **catalogue.card(key), "rank": row["rank"],
                "visual_score": round(float(row["visual_score"]), 4),
                "personal_score": row.get("personal_score"),
                "explanation": " ".join(supported) or "No supported claims were identified.",
                "verdicts": [v["verdict"] for v in verdicts],
                "unverified_text": explanation["text_before"],
            })
        return {"items": items[:len(ranked)], "closest": items[len(ranked):], "crops": crops, "visual": mode, "profile": profile,
                "personal_model": None if profile in {"visual", "cold"} else self._saved.name if self._saved else "Repurchase",
                "ranking": ranking, "generator": "hf" if options.get("hf") else "template"}
