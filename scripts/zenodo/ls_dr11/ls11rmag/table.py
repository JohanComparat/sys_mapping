"""Column store of the summary table: one memory-mappable ``.npy`` file per column.

The summary FITS table (~130M rows x 430 B) does not fit in memory and is row-major, so every
column read would scan the whole file. :func:`convert` writes each column once to
``<dir>/<COLUMN>.npy``; :func:`load` memory-maps the columns asked for. Derived columns
(magnitudes, colours, flags) are added with :func:`save` next to the original ones.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

import fitsio
import numpy as np

from .common import DR11, SUMMARY

STORE = DR11 / "bgsr21" / "summary" / "columns"


def _native_dtype(dt: np.dtype) -> np.dtype:
    return dt.newbyteorder("=") if dt.byteorder not in ("=", "|") else dt


def convert(fits_path: Path = SUMMARY, out: Path = STORE, chunk: int = 2_000_000, ext="SUMMARY") -> Path:
    out.mkdir(parents=True, exist_ok=True)
    with fitsio.FITS(str(fits_path)) as f:
        hdu = f[ext]
        n = hdu.get_nrows()
        dt = hdu.get_rec_dtype()[0]
        names = dt.names
        arrays = {}
        for c in names:
            sub = dt[c]
            arrays[c] = np.lib.format.open_memmap(out / f"{c}.npy", mode="w+",
                                                  dtype=_native_dtype(sub.base), shape=(n, *sub.shape))
        t0 = time.time()
        for start in range(0, n, chunk):
            stop = min(n, start + chunk)
            d = hdu[start:stop]
            for c in names:
                arrays[c][start:stop] = d[c]
            print(f"{stop}/{n} rows ({time.time() - t0:.0f}s)", flush=True)
        for a in arrays.values():
            a.flush()
        hdr = {k: hdu.read_header()[k] for k in hdu.read_header().keys()
               if k not in ("COMMENT", "HISTORY") and not k.startswith(("TTYPE", "TFORM", "TDIM", "TZERO", "TSCAL", "NAXIS"))}
        cutflow = f["CUTFLOW"].read()
        sweeps = f["SWEEPS"].read() if "SWEEPS" in f else None
    np.save(out / "_CUTFLOW.npy", cutflow)
    if sweeps is not None:
        np.save(out / "_SWEEPS.npy", sweeps)
    (out / "_meta.json").write_text(json.dumps({"nrows": n, "source": str(fits_path), "columns": list(names),
                                                "header": {k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                                                           for k, v in hdr.items()}}, indent=1))
    return out


def meta(store: Path = STORE) -> dict:
    return json.loads((store / "_meta.json").read_text())


def columns(store: Path = STORE) -> list[str]:
    return sorted(p.stem for p in store.glob("*.npy") if not p.stem.startswith("_"))


def load(cols: Iterable[str], store: Path = STORE, mmap: bool = True) -> dict[str, np.ndarray]:
    return {c: np.load(store / f"{c}.npy", mmap_mode="r" if mmap else None) for c in cols}


def save(cols: Mapping[str, np.ndarray], store: Path = STORE) -> None:
    n = meta(store)["nrows"]
    for k, v in cols.items():
        v = np.asarray(v)
        if len(v) != n:
            raise ValueError(f"{k}: {len(v)} rows, expected {n}")
        np.save(store / f"{k}.npy", v)


def cutflow(store: Path = STORE) -> np.ndarray:
    return np.load(store / "_CUTFLOW.npy")
