"""Build and execute the DeepFER notebook end to end.

Usage
-----
    python scripts/build_notebook.py                 execute everything (needs the project venv)
    python scripts/build_notebook.py --keep-outputs  update the text only

``--keep-outputs`` reassembles the notebook from the cell modules and copies the saved
outputs across without running any code. It stops if a code cell differs from the
executed notebook in anything except comments, so outputs always belong to their code.

What it does
------------
1. Assembles the notebook from the three cell modules in ``scripts/nb_cells_part*.py``.
2. Executes every cell with the project-local ``DeepFER (project venv)`` kernel.
3. Writes the executed notebook to ``notebooks/DeepFER_Facial_Emotion_Recognition.ipynb``.

The notebook itself regenerates all figures, the saved models, metadata and result
tables, so this script is the single entry point for the whole analysis.  Progress
is written to ``scripts/_tmp/notebook_progress.log`` so a long run can be monitored.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from facts import facts, failed_claims, fill  # noqa: E402
from nb_cells_part1 import add as part1  # noqa: E402
from nb_cells_part2 import add as part2  # noqa: E402
from nb_cells_part3 import add as part3  # noqa: E402

NOTEBOOK_DIR = ROOT / "notebooks"
NB_PATH = NOTEBOOK_DIR / "DeepFER_Facial_Emotion_Recognition.ipynb"
PROGRESS = SCRIPTS / "_tmp" / "notebook_progress.log"


def build_cells():
    """All cells in order. ``<<name>>`` in the text is filled from models/results.json."""
    cells: list[tuple[str, str]] = []
    values = facts()

    def md(src: str) -> None:
        cells.append(("md", fill(src.strip("\n"), values)))

    def code(src: str) -> None:
        cells.append(("code", src.strip("\n")))

    part1(md, code)
    part2(md, code)
    part3(md, code)
    return cells


def without_comments(src: str) -> list[str]:
    return [line.rstrip() for line in src.splitlines() if not line.strip().startswith("#")]


def keep_outputs(cells) -> None:
    """Refresh the Markdown and carry the recorded outputs over (no execution)."""
    old = nbformat.read(NB_PATH, as_version=4)
    done = [c for c in old.cells if c.cell_type == "code"]
    new = [src for kind, src in cells if kind == "code"]
    if len(done) != len(new):
        raise SystemExit(f"{len(new)} code cells in the sources, {len(done)} in the notebook: run a full build")
    for i, (cell, src) in enumerate(zip(done, new), start=1):
        if without_comments(cell.source) != without_comments(src):
            raise SystemExit(f"Code cell {i} changed: run a full build")
        cell.source = src
    executed = iter(done)
    old.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else next(executed) for kind, src in cells]
    nbformat.write(old, NB_PATH)
    print(f"Updated text in {NB_PATH.name}: {len(cells)} cells, {len(done)} recorded code outputs kept, nothing executed.")


def main() -> None:
    cells = build_cells()
    if "--keep-outputs" in sys.argv[1:]:
        keep_outputs(cells)
        return
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "DeepFER (project venv)", "language": "python", "name": "deepfer"},
        "language_info": {"name": "python", "version": "3.13.5"},
        "title": "DeepFER: Facial Emotion Recognition Using Deep Learning",
        "authors": [{"name": "Mitesh Chavan"}],
    }
    nb.cells = [
        nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
        for kind, src in cells
    ]

    NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
    progress_path = PROGRESS
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    (ROOT / ".jupyter" / "ipython").mkdir(parents=True, exist_ok=True)
    os.environ["JUPYTER_PATH"] = str(ROOT / ".jupyter")
    os.environ["IPYTHONDIR"] = str(ROOT / ".jupyter" / "ipython")

    t0 = time.perf_counter()
    state = {"i": 0, "t": t0}

    def log(msg: str) -> None:
        line = f"[{time.perf_counter() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        with open(progress_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def on_cell_start(cell, cell_index=None, **kwargs):
        state["i"] += 1
        src = cell.get("source", "")
        first = src.strip().splitlines()[0][:90] if src.strip() else ""
        log(f"cell {state['i']:02d}/{n_code} START  {first}")

    def on_cell_complete(cell, cell_index=None, **kwargs):
        log(f"cell {state['i']:02d} DONE")

    progress_path.write_text("", encoding="utf-8")
    n_code = sum(1 for k, _ in cells if k == "code")
    log(f"Executing {len(cells)} cells ({n_code} code) with kernel 'deepfer' ...")
    from nbclient import NotebookClient

    client = NotebookClient(
        nb,
        timeout=5400,
        kernel_name="deepfer",
        resources={"metadata": {"path": str(NOTEBOOK_DIR)}},
        allow_errors=False,
        on_cell_start=on_cell_start,
        on_cell_complete=on_cell_complete,
    )
    try:
        client.execute()
    except Exception:
        debug_path = SCRIPTS / "_tmp" / "failed_notebook.ipynb"
        nbformat.write(nb, debug_path)
        log(f"Execution FAILED; partial notebook written to {debug_path}")
        raise
    elapsed = time.perf_counter() - t0

    errors = 0
    for c in nb.cells:
        if c.cell_type == "code":
            for out in c.get("outputs", []):
                if out.get("output_type") == "error":
                    errors += 1
    nbformat.write(nb, NB_PATH)
    keep_outputs(build_cells())  # the text now quotes the results of this run
    for claim in failed_claims():
        log(f"CHECK THE WORDING: the results no longer support '{claim}'")
    log(f"Executed {n_code} code cells in {elapsed:.1f}s with {errors} errors.")
    log(f"Notebook written to {NB_PATH.relative_to(ROOT)} ({NB_PATH.stat().st_size / 1024:.0f} KB)")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
