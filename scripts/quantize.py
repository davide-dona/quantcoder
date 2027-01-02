import dataclasses

import hydra
import numpy as np
import omegaconf
import torch
import transformers
from hydra.core import config_store

from quantcoder import corpus, outputs, quantization, variants
from quantcoder.checkpoints import hub, local


@dataclasses.dataclass
class QuantizeConfig(variants.VariantConfig):
    corpus: corpus.Corpus
    num_samples: int
    sample_seed: int


config_store.ConfigStore.instance().store(name="quantize_schema", node=QuantizeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/quantize")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: QuantizeConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant = config.variant
    if variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is served from the official checkpoint and is not quantized"
        )
    # Skip the variant if its checkpoint already exists
    writer = outputs.OutputWriter(stage=outputs.Stage.QUANTIZE, config=config)
    if writer.is_already_saved():
        print(
            f"Already saved, skipping: {writer.dir} (move it away to run the stage again)"
        )
        return

    # Seed every random draw, so each method calibrates on the same samples
    torch.manual_seed(config.sample_seed)
    generator = np.random.default_rng(config.sample_seed)
    # Download the BF16 base model and its processor
    base_dir = hub.download_base_model(config.model)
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

    with writer.draft() as draft_dir:
        print(
            f"Quantizing {variant.name} on {len(calibration_sequences)} calibration samples"
        )
        # Quantize the base model with the method's recipe, and save its checkpoint
        quantization.quantize_model(
            base_dir=base_dir,
            processor=processor,
            recipe=hydra.utils.instantiate(config.quantization.recipe, _convert_="all"),
            calibration_sequences=calibration_sequences,
            max_seq_length=config.corpus.max_seq_length,
            checkpoint_dir=local.output_checkpoint_dir(draft_dir),
        )


if __name__ == "__main__":
    main()
