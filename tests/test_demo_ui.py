"""Synthetic checks for the local demo service."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path
import threading
import sys
from types import ModuleType

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from scripts.run_demo_ui import Jobs, decode_photo, saved_checks
from src.demo_ui.catalogue import Catalogue, article_key, colour_features
from src.demo_ui.service import VECTOR_FILES, DemoService, find_vectors, is_vector_folder
from src.demo_ui.vector_index import MemoryMappedIndex, file_sha256
from src.explain.evidence import ATTRIBUTE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def demo_data(tmp_path):
    rows = []
    for i, (kind, colour) in enumerate(
        [("Dress", "Red"), ("Blouse", "Blue"), ("Skirt", "Black")], 100000001
    ):
        key = article_key(i)
        row = {field: "" for field in ATTRIBUTE_COLUMNS}
        row.update(article_id=key, prod_name=kind, product_type_name=kind,
                   colour_group_name=colour, graphical_appearance_name="Solid",
                   department_name="Ladies")
        rows.append(row)
        folder = tmp_path / "images" / key[:3]
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (80, 100), colour.lower()).save(folder / (key + ".jpg"))
    pd.DataFrame(rows).to_csv(tmp_path / "articles.csv", index=False)
    pd.DataFrame([
        {"t_dat": "2020-09-01", "customer_id": "user-a", "article_id": 100000001},
        {"t_dat": "2020-09-08", "customer_id": "user-b", "article_id": 100000002},
        {"t_dat": "2020-09-10", "customer_id": "user-a", "article_id": 100000003},
        {"t_dat": "2020-09-17", "customer_id": "user-a", "article_id": 100000003},
    ]).to_csv(tmp_path / "transactions_train.csv", index=False)
    return tmp_path


def test_colour_preview_and_safe_ids(demo_data):
    catalogue = Catalogue(demo_data)
    assert len(catalogue.examples()) == 3
    assert article_key(100000001) == "0100000001"
    with pytest.raises(ValueError):
        article_key("../secret")
    image = Image.new("RGB", (80, 100), "red")
    vector = colour_features(image)
    assert vector.shape == (192,)
    assert np.isclose(np.linalg.norm(vector), 1)
    assert catalogue.preview_search(image, 1)[0]["article_id"] == "0100000001"
    assert catalogue.thumbnail("0100000001").startswith(b"\xff\xd8")


def test_search_connects_ranking_and_explanations(demo_data):
    service = DemoService(demo_data, None, ROOT)
    image = Image.new("RGB", (80, 100), "red")
    messages = []
    result = service.search(image, {"visual": "preview", "profile": "history_1",
                                    "source_id": "0100000001"}, messages.append)
    assert messages
    assert len(result["items"]) == 2
    assert all(item["id"] != "0100000001" for item in result["items"])
    assert all("verdicts" in item and "explanation" in item for item in result["items"])
    assert result["generator"] == "template"
    cold = service.search(image, {"visual": "preview", "profile": "cold",
                                  "ranking": "weighted", "alpha": 0.1}, messages.append)
    assert cold["items"][0]["id"] == "0100000001"


def test_saved_model_scores_rerank_the_visual_list(demo_data, tmp_path):
    path = tmp_path / "scores.npz"
    np.savez(path, model="VBPR", profiles=np.array(["history_1"]), article_ids=np.array([100000001, 100000002]),
             scores=np.array([[0.5, 2.0]], np.float32))
    service = DemoService(demo_data, None, ROOT, personal_scores=path)
    image = Image.new("RGB", (80, 100), "red")
    result = service.search(image, {"visual": "preview", "profile": "history_1"}, lambda _: None)
    # 100000002 has the higher score; 100000003 is unknown to the model and goes last
    assert [item["id"] for item in result["items"]] == ["0100000002", "0100000001", "0100000003"]
    assert result["personal_model"] == "VBPR"
    cold = service.search(image, {"visual": "preview", "profile": "cold"}, lambda _: None)
    assert cold["items"][0]["id"] == "0100000001" and cold["personal_model"] is None


def test_mixed_hybrid_shows_the_closest_articles_beside_the_personal_list(demo_data, tmp_path, monkeypatch):
    monkeypatch.setattr("src.demo_ui.service.K_SHOWN", 1)
    path = tmp_path / "scores.npz"
    np.savez(path, model="VBPR", profiles=np.array(["history_1", "history_2"]),
             article_ids=np.array([100000001, 100000002, 100000003]),
             scores=np.array([[0.5, 2.0, 1.0], [2.0, 0.5, 1.0]], np.float32))
    service = DemoService(demo_data, None, ROOT, personal_scores=path)
    image = Image.new("RGB", (80, 100), "red")

    def lists(**options):
        result = service.search(image, {"visual": "preview", **options}, lambda _: None)
        return [item["id"] for item in result["items"]], [(i["id"], i["rank"]) for i in result["closest"]]

    # the closest article stays visible beside the personal choice, with its visual rank
    assert lists(profile="history_1") == (["0100000002"], [("0100000001", 1)])
    # it is not repeated when the personal list already shows it: the next one moves up
    items, closest = lists(profile="history_2")
    assert items == ["0100000001"] and closest[0][0] != "0100000001" and closest[0][1] == 2
    # one list when there is no personal order
    assert lists(profile="cold") == lists(profile="visual") == (["0100000001"], [])


def test_decode_and_jobs():
    out = BytesIO()
    Image.new("RGB", (20, 20), "blue").save(out, "PNG")
    decoded = decode_photo(base64.b64encode(out.getvalue()).decode("ascii"))
    assert decoded.size == (20, 20)
    with pytest.raises(ValueError):
        decode_photo("invalid!")
    jobs = Jobs()
    finished = threading.Event()
    job_id = jobs.start(lambda progress: (finished.wait(5), "ok")[1])
    with pytest.raises(ValueError, match="Another operation"):
        jobs.start(lambda progress: None)
    finished.set()
    assert job_id in jobs.records


def test_invalid_options_rejected(demo_data):
    service = DemoService(demo_data, None, ROOT)
    with pytest.raises(ValueError, match="Invalid search mode"):
        service.search(Image.new("RGB", (10, 10)), {"visual": "unknown"}, lambda _: None)


def test_language_model_available_by_default_without_loading_weights(demo_data, monkeypatch):
    import src.explain.generator as generator
    import src.explain.hf_client as hf_client

    sentinel = object()
    monkeypatch.setattr(hf_client, "load_hf_client", lambda config: sentinel)
    monkeypatch.setattr(generator, "LLMGenerator", lambda **kwargs: kwargs["client"])
    service = DemoService(demo_data, None, ROOT)
    assert service.status()["llm_enabled"] is True
    assert service._generator is None
    assert service._explanation_generator(True, lambda _: None) is sentinel


def test_fashionclip_sample_wires_real_search_with_fake_encoder(demo_data, monkeypatch):
    class FakeEncoder:
        name = "fashionclip"
        model_id = "fake-encoder"

        def __init__(self, name):
            assert name == self.name

        def embed_images(self, images, batch_size=16):
            return np.stack([colour_features(image) for image in images])

    module = ModuleType("src.retrieval.embed")
    module.FrozenImageEncoder = FakeEncoder
    monkeypatch.setitem(sys.modules, "src.retrieval.embed", module)
    service = DemoService(demo_data, None, ROOT)
    result = service.search(Image.new("RGB", (80, 100), "red"),
                            {"visual": "fashionclip_sample", "detect": False}, lambda _: None)
    assert result["visual"] == "fashionclip_sample"
    assert result["items"][0]["id"] == "0100000001"
    assert service._sample_index is not None


def test_saved_checks_never_exposes_final_outputs(tmp_path):
    import json

    rq2 = tmp_path / "outputs" / "demo_ui" / "rq2_smoke"
    rq3 = tmp_path / "outputs" / "demo_ui" / "rq3_validation"
    rq2.mkdir(parents=True)
    rq3.mkdir(parents=True)
    (rq2 / "baseline_results.json").write_text(
        json.dumps({"final": True, "models": {"unsafe": {}}}), encoding="utf-8"
    )
    (rq3 / "rq3_run.json").write_text(
        json.dumps({"period": "test", "counts": {"explanations": 200}}), encoding="utf-8"
    )
    assert saved_checks(tmp_path) == {}


def _vector_folder(folder: Path, files=VECTOR_FILES) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in files:
        (folder / name).write_bytes(b"x")
    return folder


def test_vectors_need_all_three_files_and_are_found_under_any_name(tmp_path):
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    assert find_vectors(root) is None
    partial = _vector_folder(root / "data" / "2627RS_hm_vectors", VECTOR_FILES[:2])
    assert not is_vector_folder(partial) and find_vectors(root) is None
    (partial / VECTOR_FILES[2]).write_bytes(b"x")
    assert find_vectors(root) == partial          # manifest.json is optional
    preferred = _vector_folder(root / "data" / "hm_vectors")
    assert find_vectors(root) == preferred


def test_status_reports_vectors_only_when_complete(demo_data, tmp_path):
    folder = _vector_folder(tmp_path / "vec", VECTOR_FILES[:2])
    assert DemoService(demo_data, folder, ROOT).status()["vectors"] is False
    (folder / VECTOR_FILES[2]).write_bytes(b"x")
    assert DemoService(demo_data, folder, ROOT).status()["vectors"] is True


def test_memory_mapped_search_matches_dense(tmp_path):
    import json

    rng = np.random.default_rng(8)
    vectors = rng.normal(size=(17, 8)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors.astype(np.float16)
    mask = np.ones(17, dtype=bool)
    mask[[2, 9]] = False
    vectors[~mask] = 0
    np.save(tmp_path / "article_ids.npy", np.arange(100, 117, dtype=np.int64))
    np.save(tmp_path / "has_image.npy", mask)
    np.save(tmp_path / "fashionclip_vectors_fp16.npy", vectors)
    names = ("article_ids.npy", "has_image.npy", "fashionclip_vectors_fp16.npy")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "sha256": {name: file_sha256(tmp_path / name) for name in names}
    }), encoding="utf-8")
    index = MemoryMappedIndex(tmp_path, block_size=4)
    query = rng.normal(size=(2, 8)).astype(np.float32)
    query /= np.linalg.norm(query, axis=1, keepdims=True)
    scores, rows, crops = index.search(query, 5)
    dense = vectors.astype(np.float32)
    dense[mask] /= np.linalg.norm(dense[mask], axis=1, keepdims=True)
    similarity = query @ dense.T
    similarity[:, ~mask] = -np.inf
    expected = np.argsort(-similarity.max(axis=0), kind="stable")[:5]
    assert np.array_equal(rows, expected)
    assert np.allclose(scores, similarity[:, rows].max(axis=0), atol=1e-6)
    assert np.array_equal(crops, similarity[:, rows].argmax(axis=0))


def test_full_catalogue_wires_memory_mapped_index(demo_data, tmp_path, monkeypatch):
    class FakeEncoder:
        name = "fashionclip"
        model_id = "fake-encoder"

        def __init__(self, name):
            assert name == self.name

        def embed_images(self, images, batch_size=16):
            return np.stack([colour_features(image) for image in images])

    module = ModuleType("src.retrieval.embed")
    module.FrozenImageEncoder = FakeEncoder
    monkeypatch.setitem(sys.modules, "src.retrieval.embed", module)
    vectors = tmp_path / "vectors"
    vectors.mkdir()
    keys = sorted(Catalogue(demo_data).pool)
    np.save(vectors / "article_ids.npy", np.array(keys, dtype=np.int64))
    np.save(vectors / "has_image.npy", np.ones(len(keys), dtype=bool))
    features = []
    for key in keys:
        with Image.open(Catalogue(demo_data).image_path(key)) as image:
            features.append(colour_features(image))
    np.save(vectors / "fashionclip_vectors_fp16.npy", np.stack(features).astype(np.float16))
    service = DemoService(demo_data, vectors, ROOT)
    result = service.search(Image.new("RGB", (80, 100), "red"),
                            {"visual": "fashionclip", "detect": False}, lambda _: None)
    assert result["items"][0]["id"] == "0100000001"
    assert isinstance(service._index, MemoryMappedIndex)


def test_preview_cache_reused(demo_data, tmp_path):
    cache = tmp_path / "cache" / "preview.npz"
    first = Catalogue(demo_data, cache)
    image = Image.new("RGB", (80, 100), "red")
    expected = first.preview_search(image, 2)
    assert cache.is_file()
    second = Catalogue(demo_data, cache)
    assert second.preview_search(image, 2) == expected


def test_job_cancellation_at_checkpoint():
    import time

    jobs = Jobs()
    gate = threading.Event()
    def action(progress):
        gate.wait(5)
        progress("Checkpoint")
        return "unexpected"
    job_id = jobs.start(action)
    assert jobs.cancel(job_id)
    gate.set()
    deadline = time.monotonic() + 5
    while jobs.get(job_id)["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.01)
    assert jobs.get(job_id)["state"] == "cancelled"
