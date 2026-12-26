# Local Photo to Shop workspace

Run from the repository root in PowerShell.

    .\.venv\Scripts\python.exe scripts/run_demo_ui.py --data D:\irs_proje

Open http://127.0.0.1:8501 if the browser does not open automatically. Stop the
server with Ctrl+C. You can also double-click run_demo_ui.bat. The server
defaults to the repository's data/ directory when it contains articles.csv,
otherwise to the repository's parent directory.

The data directory should contain articles.csv, transactions_train.csv and
images/ in the original H&M layout. Do not commit these files. Set a different
directory with --data PATH. Use --port 8502 if the default port is busy.
The interface binds to 127.0.0.1 only.

The lightweight default limits numerical libraries to two CPU threads. Set
PHOTO_SHOP_THREADS to a value from 1 to 4 before launch to change this limit.
The preview index is cached under outputs/demo_ui/cache/. To prepare it ahead
of time, run the following command.

    .\.venv\Scripts\python.exe scripts/run_demo_ui.py --data D:\irs_proje --prepare-preview

## Shopping demo

1. Choose a catalogue sample or upload a JPG, PNG or WebP below 8 MB.
2. Select a visual retrieval mode.
   - Local colour preview searches a deterministic sample of up to 600 images
     using colour histograms. It works offline and is not an RQ1 score.
   - FashionCLIP local image sample builds actual embeddings for 32 images.
     It needs the RQ1 dependencies, model weights and time on first use.
   - FashionCLIP full catalogue needs the team's private hm_vectors folder.
     Pass --vectors D:\path\to\hm_vectors if it is not detected automatically.
3. Choose a returning or new shopper to exercise the repurchase reranker.
   The first personalized run scans the transactions CSV and can take minutes.
   Profiles are anonymous in the interface. Visual-only mode avoids this scan.
4. Run the recommendation. Expand a card's claim checks to see the unverified
   draft and verdict counts. The card shows a short selection of supported
   claims. The default generator is a template.
5. Optional language-model generation uses configs/rq3_model.yaml. Select
   the language-model checkbox to use it. The model loads on the first
   recommendation run with the checkbox selected. It can download large
   weights and needs sufficient memory. CPU inference can be very slow.
   The older --enable-llm and --allow-cpu-llm flags remain accepted.

Garment detection is off by default. Enable it only when needed. Stop an
operation with the Stop operation button. Cancellation takes effect at the
next safe checkpoint and cannot interrupt a model download or inference step.

Install the base dependencies with python -m pip install -r requirements.txt.
For FashionCLIP install PyTorch appropriate for your hardware and
python -m pip install -r requirements-rq1.txt. For the language model install
python -m pip install -r requirements-rq3.txt. Use the same environment
to start the server.

## Project checks

The second tab runs pytest, a small RQ2 validation check, and a template-based
RQ3 validation check. It also displays saved RQ1 aggregate results. The RQ2
and RQ3 checks read the local transactions file and write under
outputs/demo_ui/. They do not score the reserved H&M test week.

For full reproducible experiments, follow docs/rq1.md and
docs/rq3_howto.md, and use the RQ2 commands in README.md. The interface
does not replace full benchmark runs or human auditing. DeepFashion images
and H&M data remain local. Uploaded photos are processed in memory and are
not written by the interface. Model libraries may contact their model hub
to download weights.
