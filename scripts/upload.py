import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import variants
from quantcoder.checkpoints import hub, local

config_store.ConfigStore.instance().store(
    name="upload_schema", node=variants.VariantConfig
)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/upload")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: variants.VariantConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant = config.variant
    quantize_output = local.quantize_output(variant)
    # Read how the checkpoint was calibrated, which its model card tells
    quantize_config = quantize_output.read_config()
    print(f"Uploading {variant.name} to {hub.QUANTIZED_MODELS_REPO}")
    # Upload the checkpoint with its card and the base model's license to the variant's branch
    commit = hub.upload_quantized_model(
        variant=variant,
        checkpoint_dir=local.output_checkpoint_dir(quantize_output.dir),
        corpus_hf_id=quantize_config["corpus"]["hf_id"],
        num_samples=quantize_config["num_samples"],
        max_seq_length=quantize_config["corpus"]["max_seq_length"],
    )
    print(f"Uploaded {variant.name} at commit {commit}")


if __name__ == "__main__":
    main()
