"""``sys_mapping.masks`` for the drivers of this folder, also where the package cannot be imported.

The package ``__init__`` imports jax; ``masks.py`` needs only numpy, scipy, healpy and astropy.
On a cluster environment without jax, the module is loaded from its file instead.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

try:
    from sys_mapping import masks
except ImportError:
    _path = pathlib.Path(__file__).resolve().parents[2] / "sys_mapping" / "masks.py"
    _spec = importlib.util.spec_from_file_location("sys_mapping_masks", _path)
    masks = importlib.util.module_from_spec(_spec)
    sys.modules["sys_mapping_masks"] = masks
    _spec.loader.exec_module(masks)

__all__ = ["masks"]
