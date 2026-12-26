"""Run the original local UI and retry if the server exits."""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path
import runpy
import sys
import time
import traceback


def main():
    root = Path(__file__).resolve().parents[1]
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / "persistent_ui.log"
    if log_path.exists() and log_path.stat().st_size > 5 * 1024 * 1024:
        log_path.replace(logs / "persistent_ui.previous.log")
    app = root / "scripts" / "run_demo_ui.py"
    delay = 3
    while True:
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                print(f"[{datetime.now().isoformat(timespec='seconds')}] Starting original UI")
                sys.argv = [str(app), "--data", str(root.parent), "--port", "8502", "--no-browser"]
                try:
                    runpy.run_path(str(app), run_name="__main__")
                except (Exception, SystemExit):
                    traceback.print_exc()
                print(f"Server exited. Retrying in {delay} seconds.")
        time.sleep(delay)
        delay = min(delay * 2, 60)


if __name__ == "__main__":
    main()
