import torch


def select_device(requested="auto"):
    if requested not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError("Device must be auto, cuda, mps, or cpu.")

    cuda_available = torch.cuda.is_available()
    mps_available = torch.backends.mps.is_available()
    if requested == "auto":
        if cuda_available:
            return "cuda"
        if mps_available:
            return "mps"
        return "cpu"
    if requested == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested, but PyTorch cannot access it.")
    if requested == "mps" and not mps_available:
        raise RuntimeError("MPS was requested, but PyTorch cannot access it.")
    return requested
