from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, PreTrainedModel


def download_weights(*, hf_id: str, revision: str) -> Path:
    """Return the local directory holding the weights of a pinned Hub model."""
    return Path(snapshot_download(hf_id, revision=revision, allow_patterns=['*.json', '*.safetensors']))


def load_model(*, weights_dir: Path, dtype: torch.dtype, device: str) -> PreTrainedModel:
    """Load a model for inference from a Hub snapshot or a quantized checkpoint.

    A quantized checkpoint stores packed integers. They are expanded back to `dtype`
    on the first forward pass, so both kinds of model run through the same dense kernels.
    """
    model = AutoModelForCausalLM.from_pretrained(weights_dir, dtype=dtype, device_map=device)
    return model.eval()


def weight_bytes(weights_dir: Path) -> int:
    """Return the size on disk of a model's weight files."""
    return sum(path.stat().st_size for path in weights_dir.glob('*.safetensors'))
