import dataclasses

import datasets
import hydra
import llmcompressor
import numpy as np
import omegaconf
import torch
import transformers
from compressed_tensors import offload
from hydra.core import config_store
from llmcompressor import utils as llmcompressor_utils

from quantcoder import config_schemas, corpus, hub, model_variants
from quantcoder.runs import pipeline


@dataclasses.dataclass
class QuantizeConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    corpus: config_schemas.CorpusConfig = omegaconf.MISSING
    num_samples: int = omegaconf.MISSING
    max_seq_length: int = omegaconf.MISSING
    sample_seed: int = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(name="quantize_schema", node=QuantizeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/quantize")
def main(config: QuantizeConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    if model_variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is served from the official checkpoint and is not quantized"
        )
    # Skip the variant if its checkpoint already exists
    run = pipeline.QUANTIZE.run_of(
        output_root=config.output_root, variant=model_variant
    )
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    # Seed every random draw, so each method calibrates on the same samples
    torch.manual_seed(config.sample_seed)
    generator = np.random.default_rng(config.sample_seed)
    # Download the BF16 base model and its processor
    base_dir = hub.download_weights(
        model_variants.WeightSource.from_config(config.model)
    )
    processor = transformers.AutoProcessor.from_pretrained(base_dir)
    # Sample the calibration rows from the part of the corpus that is not held out, and encode them
    calibration_rows = corpus.sample_rows(
        corpus.calibration_pool(config.corpus),
        num_samples=config.num_samples,
        generator=generator,
    )
    calibration_set = datasets.Dataset.from_dict(
        {
            "input_ids": corpus.encode_rows(
                calibration_rows,
                tokenizer=processor.tokenizer,
                max_seq_length=config.max_seq_length,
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
        with llmcompressor_utils.load_context(
            transformers.AutoModelForImageTextToText, load_mtp=False
        ):
            model = transformers.AutoModelForImageTextToText.from_pretrained(
                base_dir, dtype=torch.bfloat16, device_map="auto_offload"
            )
        offload.set_onload_device(model, "cuda")
        # Calibrate and quantize the model with the method's recipe
        llmcompressor.oneshot(
            model=model,
            processor=processor,
            recipe=model_variants.quantization_recipe(config.quantization),
            dataset=calibration_set,
            num_calibration_samples=config.num_samples,
            max_seq_length=config.max_seq_length,
            shuffle_calibration_samples=False,
        )
        # Save the compressed checkpoint with its processor, for the upload stage
        model.save_pretrained(pipeline.checkpoint_dir(work_dir), save_compressed=True)
        processor.save_pretrained(pipeline.checkpoint_dir(work_dir))

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
