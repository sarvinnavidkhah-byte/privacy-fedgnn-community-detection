"""Utility functions for reproducibility."""
import os
import random
import numpy as np

try:
    import torch
except ImportError:
    torch = None


def set_seed(seed: int = 42) -> None:
    """Set random seeds for Python, NumPy, and PyTorch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Run command:
# python -c "from src.utils.seed import set_seed; set_seed(42); print('seed ok')"
