import torch
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from collections import defaultdict
from typing import Any, Iterator

from .recordings_io import save_recordings, open_recordings

class _Pending:
    """A GPU->CPU copy queued on the current CUDA stream. Reading it waits only for that copy."""
    def __init__(self, t: torch.Tensor) -> None:
        self.buf = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True)
        self.buf.copy_(t.detach(), non_blocking=True)       # same stream as the producing kernels -> correctly ordered
        self.event = torch.cuda.Event()
        self.event.record()

    def result(self) -> np.ndarray:
        self.event.synchronize()
        return self.buf.numpy()

def _flatten_sequence(key: str, value: Any) -> Iterator[tuple[str, Any]]:
    """lists / tuples of tensors become key_0, key_1, ... (one recording per layer)."""
    if isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from _flatten_sequence(f"{key}_{i}", v)
    else:
        yield key, value

class Recorder:
    def __init__(self, leading_dim: str = "epoch") -> None:
        self.leading_dim = leading_dim
        self.recordings: dict[str, list] = defaultdict(list)

    def record(self, **items) -> None:
        def _flatten_all(items: dict) -> Iterator[tuple[str, Any]]:
            for key, value in items.items():
                yield from _flatten_sequence(key, value)

        for key, value in _flatten_all(items):
            if isinstance(value, torch.Tensor):
                value = _Pending(value) if value.is_cuda else value.detach().clone().numpy()
            self.recordings[key].append(value)

    def save(self, dir: Path, dims: dict[str, tuple[str]]) -> None:
        def _format_data(data: _Pending | Any) -> np.ndarray:
            return np.stack([d.result() if isinstance(d, _Pending) else np.asarray(d) for d in data])

        np_recordings = {key: _format_data(values) for key, values in self.recordings.items()}
        save_recordings(dir / f"data_{self.leading_dim}s.zarr", np_recordings, dims, leading_dim=self.leading_dim)

    def clear(self) -> None:
        self.recordings = defaultdict(list)

def load_recordings(path: Path, leading_dim: str = "epochs") -> dict[str, np.ndarray]:
    """Read everything back into memory as ``{name: np.ndarray}`` with the original dtypes."""
    with open_recordings(path / f"data_{leading_dim}.zarr") as ds:
        return {name: ds[name].values for name in ds.data_vars}

def load_seeds(run_dir: Path, leading_dim: str = "epochs") -> xr.Dataset:
    paths = sorted(run_dir.glob(f"seed=*/raw_outputs/data_{leading_dim}.zarr"))
    seeds = [int(next(part.split("=")[1] for part in p.parts if part.startswith("seed="))) for p in paths]
    dsets = [open_recordings(p) for p in paths]      # chunks=None: plain numpy, no dask needed
    return xr.concat(dsets, dim=pd.Index(seeds, name="seed"))