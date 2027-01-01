import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import model_variants, runs
from quantcoder.hub import checkpoints, model_card


@dataclasses.dataclass
class UploadConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization


config_store.ConfigStore.instance().store(name="upload_schema", node=UploadConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/upload")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: UploadConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.of(
        base_model=config.model, quantization=config.quantization
    )
    # Describe the checkpoint as its quantize run made it
    quantize_run = runs.StageRun(stage=runs.Stage.QUANTIZE, variant=model_variant)
    quantize_config = quantize_run.read_config()
    card = model_card.variant_card(
        variant=model_variant,
        base_model=config.model,
        corpus_hf_id=quantize_config["corpus"]["hf_id"],
        num_samples=quantize_config["num_samples"],
        max_seq_length=quantize_config["corpus"]["max_seq_length"],
    )
    print(f"Uploading {model_variant.name} to {checkpoints.VARIANTS_REPO}")
    # Publish the checkpoint with its card and the base model's license to the variant's branch
    commit = checkpoints.publish_variant(
        variant=model_variant,
        checkpoint_dir=quantize_run.dir / runs.CHECKPOINT_DIR_NAME,
        model_card=card,
        license_path=checkpoints.download_license(config.model),
    )
    print(f"Uploaded {model_variant.name} at commit {commit}")


if __name__ == "__main__":
    main()
