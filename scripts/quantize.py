import time
from dataclasses import dataclass
from pathlib import Path

import hydra
import numpy as np
import torch
from compressed_tensors.offload import set_onload_device
from datasets import Dataset
from hydra.core.config_store import ConfigStore
from hydra.utils import instantiate
from llmcompressor import oneshot
from llmcompressor.utils import load_context
from omegaconf import MISSING, OmegaConf
from transformers import AutoModelForImageTextToText, AutoProcessor

from quantcoder.config import CorpusConfig, ModelConfig, QuantizationConfig
from quantcoder.corpus import calibration_pool, encode_rows, sample_rows
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.runs import open_run, write_json, write_run_record


@dataclass
class QuantizeConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    corpus: CorpusConfig = MISSING
    # Every quantization method calibrates on the same samples, in the same order, at the same length.
    num_samples: int = 256
    max_seq_length: int = 2048
    sample_seed: int = 0
    enable_thinking: bool = False
    output_root: str = "outputs"


ConfigStore.instance().store(name="quantize_schema", node=QuantizeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/quantize")
def main(config: QuantizeConfig) -> None:
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    if model_variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is served from the official checkpoint and is not quantized"
        )
    run_dir = Path(config.output_root) / "quantize" / model_variant.name
    if run_dir.exists():
        print(f"Already complete, skipping: {run_dir}")
        return

    torch.manual_seed(config.sample_seed)
    generator = np.random.default_rng(config.sample_seed)
    base_dir = download_weights(
        WeightSource(repo_id=config.model.hf_id, revision=config.model.revision)
    )
    processor = AutoProcessor.from_pretrained(base_dir)

    pool = calibration_pool(
        hf_id=config.corpus.hf_id,
        revision=config.corpus.revision,
        split_seed=config.corpus.split_seed,
        heldout_size=config.corpus.heldout_size,
    )
    calibration_rows = sample_rows(
        pool,
        num_samples=config.num_samples,
        generator=generator,
    )
    calibration_set = Dataset.from_dict(
        {
            "input_ids": encode_rows(
                calibration_rows,
                tokenizer=processor.tokenizer,
                max_seq_length=config.max_seq_length,
                enable_thinking=config.enable_thinking,
            )
        }
    )

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage="quantize",
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={
                "base_commit": base_dir.name,
                "gpu": torch.cuda.get_device_name(),
            },
        )
        print(
            f"Quantizing {model_variant.name} on {len(calibration_rows)} calibration samples"
        )
        with load_context(AutoModelForImageTextToText, load_mtp=False):
            model = AutoModelForImageTextToText.from_pretrained(
                base_dir, dtype=torch.bfloat16, device_map="auto_offload"
            )
        set_onload_device(model, "cuda")

        start = time.perf_counter()
        oneshot(
            model=model,
            processor=processor,
            recipe=instantiate(config.quantization.method.recipe, _convert_="all"),
            dataset=calibration_set,
            num_calibration_samples=config.num_samples,
            max_seq_length=config.max_seq_length,
            shuffle_calibration_samples=False,
        )
        seconds = time.perf_counter() - start

        checkpoint_dir = work_dir / "checkpoint"
        model.save_pretrained(checkpoint_dir, save_compressed=True)
        processor.save_pretrained(checkpoint_dir)
        checkpoint_bytes = sum(
            path.stat().st_size for path in checkpoint_dir.glob("*.safetensors")
        )
        write_json(
            work_dir / "summary.json",
            {
                "checkpoint_bytes": checkpoint_bytes,
                "quantization_seconds": seconds,
                "calibration_row_ids": list(calibration_rows["row_id"]),
            },
        )

    print(f"Quantized in {seconds:.0f}s, checkpoint {checkpoint_bytes / 1e9:.2f} GB")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
