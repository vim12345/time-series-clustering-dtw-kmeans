import numpy as np

def set_seed(seed: int = 42):
    import random
    import os
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

def ensure_channel_last(x: np.ndarray) -> np.ndarray:
    """Ensure shape is (n_series, length, 1)."""
    if x.ndim == 2:
        x = x[:, :, np.newaxis]
    return x
