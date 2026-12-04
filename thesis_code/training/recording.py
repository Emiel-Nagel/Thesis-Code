import torch
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, Future
from collections import defaultdict

from .recordings_io import save_recordings, open_recordings

_pool = ThreadPoolExecutor(max_workers=1)

def gpu_to_cpu_async(t: torch.Tensor) -> Future:
    # ensures gpu doesn't have to sync with cpu when copying a tensor to cpu
    t = t.detach()
    return _pool.submit(lambda: t.to("cpu"))  # returns a Future

class Recorder:
    def __init__(self) -> None:
        self.recordings = defaultdict(list)

    def record(self, **items) -> None:
        for key, value in items:
            if isinstance(value, torch.Tensor):
                value = gpu_to_cpu_async(value.detach().clone())
            self.recordings[key].append(value)

    def save(self, path: Path) -> None:
        np_recordings = {k: np.asarray(v) for k, v in self.recordings.items()}
        save_recordings(path, np_recordings)

    def clear(self) -> None:
        self.recordings = defaultdict(list)

def load_recordings(path: Path) -> dict[str, np.ndarray]:
    """Read everything back into memory as ``{name: np.ndarray}`` with the original dtypes."""
    with open_recordings(path) as ds:
        return {name: ds[name].values for name in ds.data_vars}