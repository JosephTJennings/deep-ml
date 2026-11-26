# Cell 1
import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # softmax = e^x / (sum(e^x..y))
    scores = torch.tensor(scores)
    scores = torch.exp(scores)
    scores = scores / sum(scores)
    return scores.tolist()