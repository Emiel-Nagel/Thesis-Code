import numpy as np
import tonic
import tonic.transforms as transforms
from typing import Any
from dataclasses import dataclass

@dataclass(frozen=True)
class TrimByActivity:
    activity_threshold: int   # min spikes per fine bin to count as "active"
    n_time_bins: int          # 10 ms resolution for the activity profile

    def __call__(self, events: np.ndarray) -> np.ndarray:
        assert all(k in events.dtype.names for k in ("x", "t", "p"))

        t = events["t"].astype(np.int64)
        t = t - t.min()

        bin_width = t.max() // self.n_time_bins
        spike_rates = np.bincount(t // bin_width) / (bin_width * 1e-6)      # spikes per second, summed over all channels
        active_timepoints = np.flatnonzero(spike_rates >= self.activity_threshold)

        t_start = active_timepoints[0] * bin_width           # first active bin
        t_end = (active_timepoints[-1] + 1) * bin_width      # end of last active bin
        keep_timepoints = (t >= t_start) & (t < t_end)              # middle gaps are kept

        out = events[keep_timepoints].copy()
        out["t"] = t[keep_timepoints] - t_start
        return out

def get_transform_trim_and_scale(activity_threshold: float, n_timepoints: int = 10000) -> Any:
    return tonic.transforms.Compose(
        [
            TrimByActivity(
                activity_threshold=activity_threshold,
                n_time_bins=n_timepoints,
            ),
            transforms.ToFrame(
                sensor_size=tonic.datasets.SHD.sensor_size,
                n_time_bins=n_timepoints,
                start_time=0,
            )
        ]
    )