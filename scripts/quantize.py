import dataclasses

import hydra
import numpy as np
import omegaconf
import torch
import transformers
from hydra.core import config_store

from quantcoder import corpus, model_variants, quantization, runs
from quantcoder.hub import checkpoints


@dataclasses.dataclass
class QuantizeConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    corpus: corpus.Corpus
    num_samples: int
    sample_seed: int


config_store.ConfigStore.instance().store(name="quantize_schema", node=QuantizeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/quantize")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: QuantizeConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant(
        base_model=config.model, quantization=config.quantization
    )
    if model_variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is served from the official checkpoint and is not quantized"
        )
    # Skip the variant if its checkpoint already exists
    run = runs.StageRun(stage=runs.Stage.QUANTIZE, variant=model_variant)
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Seed every random draw, so each method calibrates on the same samples
    torch.manual_seed(config.sample_seed)
    generator = np.random.default_rng(config.sample_seed)
    # Download the BF16 base model and its processor
    base_dir = checkpoints.download_base_weights(config.model)
    processor = transformers.AutoProcessor.from_pretrained(base_dir)
    # Sample the calibration rows from the part of the corpus that is not held out, and encode them
    calibration_rows = corpus.sample_rows(
        config.corpus.calibration_pool(),
        num_samples=config.num_samples,
        generator=generator,
    )
    calibration_sequences = corpus.encode_rows(
        calibration_rows,
        tokenizer=processor.tokenizer,
        max_seq_length=config.corpus.max_seq_length,
    )

    with run.open(
        config=config,
        environment={
            "base_commit": base_dir.name,
            "gpu": torch.cuda.get_device_name(),
        },
    ) as work_dir:
        print(
            f"Quantizing {model_variant.name} on {len(calibration_sequences)} calibration samples"
        )
        # Quantize the base model with the method's recipe, and save its checkpoint
        quantization.quantize_model(
            base_dir=base_dir,
            processor=processor,
            recipe=hydra.utils.instantiate(config.quantization.recipe, _convert_="all"),
            calibration_sequences=calibration_sequences,
            max_seq_length=config.corpus.max_seq_length,
            checkpoint_dir=work_dir / runs.CHECKPOINT_DIR_NAME,
        )


if __name__ == "__main__":
    main()
