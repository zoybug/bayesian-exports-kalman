# optional cuda path: pytensor "pytorch" mode (needs cuda torch). jax gpu on native windows is a pain — use wsl/linux if you want jax.
# call apply_compute_device once per process before building pymc models.

from __future__ import annotations

def apply_compute_device(device: str = "cpu") -> str:
    # returns "cpu" or "cuda" after flipping pytensor flags (and maybe torch defaults)
    d = device.lower().strip()
    if d not in {"cpu", "cuda", "gpu"}:
        raise ValueError("device must be 'cpu', 'cuda', or 'gpu'")
    if d == "gpu":
        d = "cuda"
    if d == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError as e:
        raise RuntimeError(
            "CUDA requested but PyTorch is not installed. Install a CUDA-enabled torch "
            "wheel (see requirements-gpu.txt), or run with --device cpu."
        ) from e

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but torch.cuda.is_available() is False. Install an NVIDIA "
            "driver + CUDA-capable PyTorch build, then retry. Use --device cpu to fall back."
        )

    if hasattr(torch, "set_default_device"):
        torch.set_default_device("cuda")
    else:
        print(
            "Warning: torch.set_default_device missing (old PyTorch). "
            "Some ops may remain on CPU; upgrade torch for reliable GPU tensors."
        )

    import pytensor

    pytensor.config.change_flags(mode="PYTORCH")

    gpu_name = torch.cuda.get_device_name(0)
    print(f"[compute_cfg] Device=cuda PyTensor mode=PYTORCH GPU={gpu_name}")
    return "cuda"
