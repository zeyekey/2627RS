"""Serve the local Photo-to-Shop testing interface on the loopback address."""

from __future__ import annotations

import argparse
import base64
import binascii
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
from typing import Callable
from urllib.parse import urlsplit
import uuid
import webbrowser

# Limit numerical thread pools before NumPy or Torch is imported.
CPU_THREADS = max(1, min(4, int(os.environ.get("PHOTO_SHOP_THREADS", "2"))))
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_variable] = str(CPU_THREADS)

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.demo_ui.catalogue import article_key
from src.demo_ui.service import VECTOR_FILES, DemoService, find_vectors, is_vector_folder

STATIC = ROOT / "ui"
MAX_BODY = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000


class LocalDemoServer(ThreadingHTTPServer):
    """Prevent multiple Windows demo servers from sharing the same port."""

    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class JobCancelled(Exception):
    """Raised at a safe checkpoint when a user cancels a job."""


class Jobs:
    """Run one expensive operation at a time and retain a small status history."""

    def __init__(self):
        self.lock = threading.Lock()
        self.records: dict[str, dict] = {}
        self.active: str | None = None
        self.cancel_event = threading.Event()

    def start(self, action: Callable) -> str:
        with self.lock:
            if self.active:
                raise ValueError("Another operation is running. Please wait for it to finish.")
            job_id = uuid.uuid4().hex
            self.active = job_id
            self.cancel_event.clear()
            self.records[job_id] = {"state": "running", "message": "Starting", "result": None}
            if len(self.records) > 12:
                oldest = next(iter(self.records))
                del self.records[oldest]

        def progress(message: str):
            if self.cancel_event.is_set():
                raise JobCancelled()
            with self.lock:
                self.records[job_id]["message"] = message

        def run():
            try:
                result = action(progress)
                if self.cancel_event.is_set():
                    raise JobCancelled()
                with self.lock:
                    self.records[job_id].update(state="done", message="Completed", result=result)
            except JobCancelled:
                with self.lock:
                    self.records[job_id].update(state="cancelled", message="Stopped", result=None)
            except Exception as exc:
                with self.lock:
                    self.records[job_id].update(state="error", message=str(exc), result=None)
            finally:
                with self.lock:
                    self.active = None

        threading.Thread(target=run, daemon=True).start()
        return job_id

    def cancel(self, job_id: str) -> bool:
        with self.lock:
            if self.active != job_id:
                return False
            self.cancel_event.set()
            self.records[job_id]["message"] = "Stopping at the next safe checkpoint."
            return True

    def get(self, job_id: str) -> dict:
        with self.lock:
            if job_id not in self.records:
                raise KeyError(job_id)
            return dict(self.records[job_id])


def decode_photo(value: str) -> Image.Image:
    """Decode an uploaded image without saving it to disk."""
    try:
        raw = base64.b64decode(value, validate=True)
        with Image.open(BytesIO(raw)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image is too large. Use an image below 25 megapixels.")
            result = ImageOps.exif_transpose(image).convert("RGB")
            result.thumbnail((1600, 1600))
            return result
    except (binascii.Error, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Please choose a valid JPG, PNG or WebP image.") from exc


def validation_check(kind: str, data: Path, progress: Callable) -> dict:
    commands = {
        "pytest": ["-m", "pytest", "-q", "-rs"],
        "rq3": ["scripts/run_rq3.py", "--data", str(data), "--out", "outputs/demo_ui/rq3_validation",
                "--period", "validation", "--n", "30", "--seed", "42", "--generator", "template"],
        "rq2": ["scripts/run_baselines.py", "--data", str(data), "--out", "outputs/demo_ui/rq2_smoke",
                "--models", "popularity,repurchase", "--trial-budget", "1", "--seeds", "42"],
    }
    if kind not in commands:
        raise ValueError("Unknown check")
    progress("Running " + kind + ". Data checks can take several minutes.")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"}
    lines = deque(maxlen=100)
    with subprocess.Popen([sys.executable, "-u", *commands[kind]], cwd=ROOT, env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        try:
            while True:
                try:
                    output, _ = process.communicate(timeout=1)
                    lines.extend(output.splitlines())
                    break
                except subprocess.TimeoutExpired:
                    progress("Running " + kind + ". Data checks can take several minutes.")
        except JobCancelled:
            process.terminate()
            try:
                process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
            raise
        code = process.returncode
    return {"kind": kind, "exit_code": code, "log": "\n".join(lines),
            "summaries": saved_checks() if code == 0 else {}}


def saved_checks(root: Path = ROOT) -> dict:
    """Read only the named, validation-only demo outputs."""
    result = {}
    def read_json(path: Path) -> dict:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            return value if isinstance(value, dict) else {}
        except (OSError, ValueError):
            return {}

    rq2 = root / "outputs" / "demo_ui" / "rq2_smoke" / "baseline_results.json"
    rq3 = root / "outputs" / "demo_ui" / "rq3_validation" / "rq3_run.json"
    if rq2.is_file():
        data = read_json(rq2)
        if data.get("final") is False:
            result["rq2"] = {
                name: {"map12": row["validation"].get("map@12_mean")}
                for name, row in data.get("models", {}).items()
                if row.get("validation", {}).get("split") == "validation"
            }
    if rq3.is_file():
        data = read_json(rq3)
        if data.get("period") == "validation":
            counts = data.get("counts", {})
            result["rq3"] = {"explanations": counts.get("explanations"),
                             "claims": counts.get("claims"),
                             "verdicts": counts.get("verdicts", {})}
    return result


def report_summary() -> dict:
    """Expose only published RQ1 aggregates from the checked-in reports."""
    summary = {}
    for mode in ("gt", "det", "det_both"):
        path = ROOT / "reports" / ("rq1_results_" + mode + ".json")
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
            summary[mode] = {
                "queries": report.get("n_queries"),
                "recall10": {name: row.get("recall_at_k", {}).get("10")
                             for name, row in report.get("results", {}).items()},
            }
    return summary


def handler_for(service: DemoService, jobs: Jobs):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PhotoToShopLocal/1"

        def log_message(self, format, *args):
            pass  # Avoid logging local paths and request details.

        def send_bytes(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data: blob:; "
                             "style-src 'self'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, code: int, value):
            self.send_bytes(code, json.dumps(value, ensure_ascii=True).encode("utf-8"),
                            "application/json; charset=utf-8")

        def local_host(self) -> bool:
            host = self.headers.get("Host", "")
            port = self.server.server_address[1]
            return host in {f"127.0.0.1:{port}", f"localhost:{port}"}

        def do_GET(self):
            if not self.local_host():
                self.send_json(403, {"error": "Local access only"})
                return
            path = urlsplit(self.path).path
            try:
                static = {"/": ("index.html", "text/html; charset=utf-8"),
                          "/app.css": ("app.css", "text/css; charset=utf-8"),
                          "/app.js": ("app.js", "text/javascript; charset=utf-8")}
                if path in static:
                    name, mime = static[path]
                    self.send_bytes(200, (STATIC / name).read_bytes(), mime)
                elif path == "/api/status":
                    self.send_json(200, {**service.status(), "reports": report_summary(),
                                         "summaries": saved_checks()})
                elif path == "/api/examples":
                    self.send_json(200, service.catalogue.examples() if service.status()["articles"] else [])
                elif path == "/api/profiles":
                    self.send_json(200, list(service.profiles()) if service.status()["transactions"] else ["visual"])
                elif re.fullmatch(r"/api/image/\d{10}", path):
                    self.send_bytes(200, service.catalogue.thumbnail(path.rsplit("/", 1)[1]), "image/jpeg")
                elif re.fullmatch(r"/api/jobs/[a-f0-9]{32}", path):
                    self.send_json(200, jobs.get(path.rsplit("/", 1)[1]))
                else:
                    self.send_json(404, {"error": "Not found"})
            except (KeyError, FileNotFoundError):
                self.send_json(404, {"error": "Local resource not found"})
            except Exception as exc:
                self.send_json(500, {"error": str(exc)})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if not self.local_host() or (origin and origin != "http://" + self.headers.get("Host", "")):
                self.send_json(403, {"error": "Local access only"})
                return
            if self.headers.get_content_type() != "application/json":
                self.send_json(415, {"error": "JSON required"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    self.send_json(413, {"error": "Request is too large"})
                    return
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                path = urlsplit(self.path).path
                if path == "/api/search":
                    source = body.get("source_id")
                    if source:
                        source = article_key(source)
                        with Image.open(service.catalogue.image_path(source)) as image:
                            photo = image.convert("RGB")
                    else:
                        photo = decode_photo(body.get("photo", ""))
                    options = {**body, "source_id": source}
                    options.pop("photo", None)
                    job_id = jobs.start(lambda progress: service.search(photo, options, progress))
                elif path == "/api/check":
                    kind = body.get("kind")
                    if kind not in {"pytest", "rq2", "rq3"}:
                        raise ValueError("Unknown check")
                    job_id = jobs.start(lambda progress: validation_check(kind, service.data, progress))
                elif path == "/api/cancel":
                    self.send_json(200, {"cancelled": jobs.cancel(str(body.get("job_id", "")))})
                    return
                else:
                    self.send_json(404, {"error": "Not found"})
                    return
                self.send_json(202, {"job_id": job_id})
            except (ValueError, TypeError, OSError, KeyError) as exc:
                self.send_json(400, {"error": str(exc)})

    return Handler


def main():
    default_data = ROOT / "data" if (ROOT / "data" / "articles.csv").is_file() else ROOT.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("PHOTO_SHOP_DATA", str(default_data))))
    parser.add_argument("--vectors", type=Path, default=os.environ.get("PHOTO_SHOP_VECTORS"))
    parser.add_argument("--personal-scores", type=Path, default=None,
                        help="profile scores exported by run_rq2_v11.py (default: outputs/rq2_v11_84d/demo_scores.npz "
                             "when present; otherwise the repurchase model is fitted on first use)")
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--prepare-preview", action="store_true", help="build the local preview cache and exit")
    parser.add_argument("--enable-llm", action="store_true", help="Compatibility flag. Language models are available by default.")
    parser.add_argument("--allow-cpu-llm", action="store_true", help="Compatibility flag. CPU inference is available by default.")
    args = parser.parse_args()
    vectors = args.vectors
    if vectors is None:
        vectors = find_vectors(ROOT)
    if vectors is not None and not is_vector_folder(Path(vectors)):
        print(f"Vector folder {vectors} is incomplete: it needs {', '.join(VECTOR_FILES)}.", flush=True)
    print(f"FashionCLIP vectors: {vectors}" if vectors else
          "FashionCLIP vectors not found: put the team's hm_vectors folder under data/ "
          "or pass --vectors PATH.", flush=True)
    saved = args.personal_scores or ROOT / "outputs" / "rq2_v11_84d" / "demo_scores.npz"
    if args.personal_scores is None and not saved.is_file():
        saved = None
    service = DemoService(args.data.resolve(), Path(vectors).resolve() if vectors else None, ROOT,
                          cache_file=ROOT / "outputs" / "demo_ui" / "cache" / "colour_preview.npz",
                          enable_llm=True, personal_scores=saved)
    if args.prepare_preview:
        service.catalogue.preview_search(Image.new("RGB", (64, 64), "white"), 1, print)
        print("Local preview cache ready.")
        return
    server = LocalDemoServer(("127.0.0.1", args.port), handler_for(service, Jobs()))
    url = f"http://127.0.0.1:{server.server_address[1]}"
    print("Photo-to-Shop local demo: " + url, flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
