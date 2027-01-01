"""Runtime details shared by training checkpoints."""

import sys


def torch_runtime(device):
    """Capture settings for the device holding the training parameters."""
    import torch

    device = torch.device(device)
    runtime = {
        "python": sys.version.split()[0],
        "pytorch": str(torch.__version__),
        "device": str(device),
    }
    if device.type == "cuda":
        runtime.update(
            gpu_name=torch.cuda.get_device_name(device),
            cuda_build_version=torch.version.cuda,
            per_process_memory_fraction=torch.cuda.get_per_process_memory_fraction(
                device
            ),
            # Legacy allow_tf32 getters can raise with per-operation overrides.
            tf32={
                "cudnn": torch.backends.cudnn.conv.fp32_precision == "tf32",
                "matmul": torch.backends.cuda.matmul.fp32_precision == "tf32",
            },
        )
    return runtime
