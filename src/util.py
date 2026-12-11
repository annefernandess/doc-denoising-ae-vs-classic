"""Sementes e dispositivo, comuns a todos os notebooks."""
import random

import numpy as np
import torch

SEED = 42


def fixar_sementes(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def escolher_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
