from __future__ import annotations
import numpy as np
from pathlib import Path
from .utils import ensure_channel_last

def generate_synthetic(n_series: int = 60, length: int = 50, noise: float = 0.1, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = n_series // 3
    t = np.linspace(0, 3*np.pi, length)

    group1 = np.sin(t) + noise * rng.standard_normal((g, length))
    group2 = np.cos(t) + noise * rng.standard_normal((g, length))
    group3 = np.linspace(0, 1, length) + noise * rng.standard_normal((g, length))

    data = np.concatenate([group1, group2, group3], axis=0)
    data = ensure_channel_last(data)
    return data

def save_series(series: np.ndarray, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, series)

if __name__ == "__main__":
    series = generate_synthetic()
    save_series(series, Path("data/series.npy"))
