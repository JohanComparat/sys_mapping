#!/usr/bin/env python3
"""Execute the tutorial notebooks in place, so that their committed outputs are current.

Read the Docs renders the outputs stored in each ``.ipynb`` and executes nothing, so a
reader sees what this script last wrote.

    python docs/tools/run_notebooks.py                  # every notebook
    python docs/tools/run_notebooks.py 01_quickstart    # one, by stem
    SYS_MAPPING_FAST=1 python docs/tools/run_notebooks.py --no-write   # CI: run, keep the files

``SYS_MAPPING_FAST=1`` makes each notebook use fewer mocks and a coarser grid.
Notebook 05 reads the Zenodo template maps from ``$SYS_MAPPING_TEMPLATES`` and falls back to
synthetic templates when it is unset; set it before writing the outputs that the docs show.
"""
from __future__ import annotations

import pathlib
import sys
import time

import nbformat
from nbclient import NotebookClient

NOTEBOOKS = pathlib.Path(__file__).resolve().parents[1] / "notebooks"
TIMEOUT_S = 1800


def run(path: pathlib.Path, write: bool) -> None:
    nb = nbformat.read(path, as_version=4)
    client = NotebookClient(nb, timeout=TIMEOUT_S, kernel_name="python3",
                            record_timing=False,
                            resources={"metadata": {"path": str(path.parent)}})
    t0 = time.perf_counter()
    client.execute()
    if write:
        nbformat.write(nb, path)
    print(f"{path.name}: executed in {time.perf_counter() - t0:.0f} s")


def main(argv: list[str]) -> int:
    write = "--no-write" not in argv
    stems = [a for a in argv if not a.startswith("--")]
    paths = sorted(NOTEBOOKS.glob("*.ipynb"))
    if stems:
        paths = [p for p in paths if p.stem in stems]
    for path in paths:
        run(path, write)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
