import torch

def encode(sample, ids):
    return torch.tensor([
        ids.get(word, 1)
        for word in sample.lower().split()
    ] or [1])