import torch
from typing import List

def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    scores = torch.tensor(scores)
    scores = torch.exp(scores)
    scores /= sum(scores)
    return torch.log(scores)
