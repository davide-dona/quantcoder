from dataclasses import dataclass

import hydra
import numpy as np
import torch
from compressed_tensors.offload import set_onload_device
from datasets import Dataset
from hydra.core.config_store import ConfigStore
from llmcompressor import oneshot
from llmcompressor.utils import load_context
from omegaconf import MISSING
from transformers import AutoModelForImageTextToText, AutoProcessor

from quantcoder.config import (
    ChatTemplateConfig,
    CorpusConfig,
    ModelConfig,
    QuantizationConfig,
    check_complete,
)
from quantcoder.corpus import calibration_pool, encode_rows, sample_rows
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource, quantization_recipe
from quantcoder.runs.pipeline import QUANTIZE, checkpoint_dir


@dataclass
class QuantizeConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    corpus: CorpusConfig = MISSING
    chat_template: ChatTemplateConfig = MISSING
    num_samples: int = MISSING
    max_seq_length: int = MISSING
    sample_seed: int = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="quantize_schema", node=QuantizeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/quantize")
def main(config: QuantizeConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    if model_variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is served from the official checkpoint and is not quantized"
        )
    # Skip the variant if its checkpoint already exists
    run = QUANTIZE.run_of(output_root=config.output_root, variant=model_variant)
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    # Seed every random draw, so each method calibrates on the same samples
    torch.manual_seed(config.sample_seed)
    generator = np.random.default_rng(config.sample_seed)
    # Download the BF16 base model and its processor
    base_dir = download_weights(WeightSource.from_config(config.model))
    processor = AutoProcessor.from_pretrained(base_dir)
    # Sample the calibration rows from the part of the corpus that is not held out, and encode them
    calibration_rows = sample_rows(
        calibration_pool(config.corpus),
        num_samples=config.num_samples,
        generator=generator,
    )
    calibration_set = Dataset.from_dict(
        {
            "input_ids": encode_rows(
                calibration_rows,
                tokenizer=processor.tokenizer,
                max_seq_length=config.max_seq_length,
                enable_thinking=config.chat_template.enable_thinking,
            )
        }
    )

    with run.open(
        config=config,
        environment={
            "base_commit": base_dir.name,
            "gpu": torch.cuda.get_device_name(),
        },
    ) as work_dir:
        print(
            f"Quantizing {model_variant.name} on {len(calibration_rows)} calibration samples"
        )
        # Load the base model in BF16, offloaded to the CPU until each layer is calibrated
        with load_context(AutoModelForImageTextToText, load_mtp=False):
            model = AutoModelForImageTextToText.from_pretrained(
                base_dir, dtype=torch.bfloat16, device_map="auto_offload"
            )
        set_onload_device(model, "cuda")
        # Calibrate and quantize the model with the method's recipe
        oneshot(
            model=model,
            processor=processor,
            recipe=quantization_recipe(config.quantization),
            dataset=calibration_set,
            num_calibration_samples=config.num_samples,
            max_seq_length=config.max_seq_length,
            shuffle_calibration_samples=False,
        )
        # Save the compressed checkpoint with its processor, for the upload stage
        model.save_pretrained(checkpoint_dir(work_dir), save_compressed=True)
        processor.save_pretrained(checkpoint_dir(work_dir))

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
