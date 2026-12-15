"""Save / load a set of numpy recordings as one compressed Zarr store, via xarray.

Layout: one store per recorder, e.g. ``<run_dir>/spikes.zarr``.
Every array has the same leading axis (``epoch`` or ``iteration``); the remaining axes are named
through ``dims`` so the store describes itself. dtypes (bool, float16, uint8, ...) are kept as-is and
compressed by the codec, so no manual packing flags are needed.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence
import time

import numpy as np
import xarray as xr
import zarr

_ZARR_V3 = int(zarr.__version__.split(".")[0]) >= 3

def _compression() -> dict[str, Any]:
    """zstd + bit-shuffle: good for sparse binary data (spikes) and fine for floats."""
    if _ZARR_V3:
        from zarr.codecs import BloscCodec

        return {"compressors": (BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle"),)}
    import numcodecs

    return {"compressor": numcodecs.Blosc(cname="zstd", clevel=5, shuffle=numcodecs.Blosc.BITSHUFFLE)}

def stack_ragged(arrays: Sequence[np.ndarray], pad_value: float = 0) -> tuple[np.ndarray, np.ndarray]:
    """Pad arrays that differ only in their first axis. Returns (padded, lengths).

    Save ``lengths`` as an extra recording (e.g. ``f"{name}_lengths"``) to know where the padding starts.
    """
    lengths = np.array([a.shape[0] for a in arrays])
    padded = np.full((len(arrays), lengths.max(), *arrays[0].shape[1:]), pad_value, dtype=arrays[0].dtype)
    for i, a in enumerate(arrays):
        padded[i, : a.shape[0]] = a
    return padded, lengths

def _replace_dir(src: Path, dst: Path, tries: int = 8) -> None:
    for i in range(tries):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(0.25 * 2**i)                # 0.25 s, 0.5 s, 1 s, ... (~1 min in total)
    shutil.copytree(src, dst)                      # last resort: copying reads files, it doesn't need exclusive access
    shutil.rmtree(src, ignore_errors=True)

def save_recordings(
    path: str | os.PathLike,
    recordings: Mapping[str, np.ndarray],
    dims: Mapping[str, Sequence[str]] | None = None,
    *,
    leading_dim: str = "epoch",
    coords: np.ndarray | None = None,
    attrs: Mapping[str, Any] | None = None,
    chunk_mb: float = 4.0,
) -> None:
    """Write ``recordings`` (name -> array, axis 0 = ``leading_dim``) to a Zarr store at ``path``.

    dims:   name -> names of the *trailing* axes, e.g. {"spikes": ("time", "neuron")}.
            Missing entries fall back to ``f"{name}_dim{i}"``.
    coords: values of the leading axis (e.g. the real epoch numbers if you don't record every epoch).
    attrs:  JSON-serialisable metadata stored on the dataset (seed, git commit, ...).
    chunk_mb: target uncompressed chunk size along the leading axis (see below).

    The store is written to a temporary directory and renamed, so a job killed mid-write never leaves
    a half-written store behind. An existing store at ``path`` is replaced.
    """
    path = Path(path)
    dims = dims or {}
    data_vars: dict[str, tuple[tuple[str, ...], np.ndarray]] = {}
    for name, arr in recordings.items():
        arr = np.asarray(arr)
        if arr.size == 0:
            continue
        trailing = tuple(dims.get(name, ()))
        if len(trailing) != arr.ndim - 1:
            if name in dims:
                raise ValueError(f"'{name}': {arr.ndim - 1} trailing axes but dims={trailing}")
            trailing = tuple(f"{name}_dim{i}" for i in range(arr.ndim - 1))
        data_vars[name] = ((leading_dim, *trailing), arr)
    if not data_vars:
        raise ValueError("no non-empty recordings to save")

    ds = xr.Dataset(data_vars, attrs=dict(attrs or {}))
    if coords is not None:
        ds = ds.assign_coords({leading_dim: np.asarray(coords)})

    codec = _compression()
    encoding = {}
    for name, var in ds.data_vars.items():
        encoding[name] = dict(codec)
        if var.ndim > 1:
            # Chunk along the leading axis only, aiming at ~chunk_mb per chunk (uncompressed): big enough to
            # avoid thousands of tiny files on a cluster filesystem, small enough to read one epoch cheaply.
            per_entry = max(1, var.dtype.itemsize * int(np.prod(var.shape[1:])))
            lead = int(min(var.shape[0], max(1, (chunk_mb * 2**20) // per_entry)))
            encoding[name]["chunks"] = (lead, *var.shape[1:])

    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_zarr(tmp, mode="w", encoding=encoding, zarr_format=3 if _ZARR_V3 else 2,
               consolidated=not _ZARR_V3)  # consolidated metadata is not part of the v3 spec
    if path.exists():
        shutil.rmtree(path)
    _replace_dir(tmp, path)

def open_recordings(path: Path, chunks: Any = None) -> xr.Dataset:
    """Open a store lazily as an ``xr.Dataset`` (nothing is read until you index / compute).

    Use this to combine seeds:  ``xr.concat([open_recordings(p) for p in paths], dim=pd.Index(seeds, name="seed"))``.
    ``chunks=None`` needs no dask; pass ``chunks={}`` to get dask arrays with the stored chunking for big reductions.
    """
    return xr.open_zarr(path, chunks=chunks, consolidated=False if _ZARR_V3 else None)