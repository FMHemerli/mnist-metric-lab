"""Backend and accelerator discovery.

This module answers the question your benchmark actually cares about: *what is
each framework running on?* On an AMD RDNA4 card the PyTorch ROCm build reports
its device through the same CUDA API surface (``torch.cuda``) but exposes a HIP
version, which is how we tell ROCm from real CUDA. TensorFlow GPU support on
consumer RDNA4 is far less reliable, so ``describe_tensorflow`` reports honestly
whether a GPU was actually found.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceInfo:
    framework: str
    framework_version: str
    accelerator: str  # human-readable, e.g. "ROCm (gfx1200)", "CUDA", "CPU"
    device_name: str

    def as_dict(self) -> dict[str, str]:
        return {
            "framework": self.framework,
            "framework_version": self.framework_version,
            "accelerator": self.accelerator,
            "device_name": self.device_name,
        }


def describe_torch() -> DeviceInfo:
    import torch

    version = torch.__version__
    hip = getattr(torch.version, "hip", None)

    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        if hip:
            accelerator = f"ROCm (HIP {hip})"
        else:
            accelerator = "CUDA"
        return DeviceInfo("torch", version, accelerator, name)

    return DeviceInfo("torch", version, "CPU", "cpu")


def describe_tensorflow() -> DeviceInfo:
    import tensorflow as tf

    version = tf.__version__
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            details = tf.config.experimental.get_device_details(gpus[0])
            name = details.get("device_name", gpus[0].name)
        except Exception:  # noqa: BLE001 - details are best-effort
            name = gpus[0].name
        # TF does not distinguish ROCm from CUDA at this level; the build does.
        accelerator = "ROCm" if "rocm" in version.lower() else "GPU (CUDA/ROCm)"
        return DeviceInfo("tensorflow", version, accelerator, name)

    return DeviceInfo("tensorflow", version, "CPU", "cpu")


def resolve_torch_device():
    """Return the best available ``torch.device`` (cuda/rocm if present)."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
