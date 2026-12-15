import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, hub, model_card, model_variants
from quantcoder.runs import pipeline


@dataclasses.dataclass
class UploadConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    hf_repo: config_schemas.HfRepoConfig = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(name="upload_schema", node=UploadConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/upload")
def main(config: UploadConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    # Find the quantize run that holds the checkpoint, and skip the variant if it is already uploaded
    quantize_run = pipeline.QUANTIZE.run_of(
        output_root=config.output_root, variant=model_variant
    )
    run = pipeline.UPLOAD.run_of(output_root=config.output_root, variant=model_variant)
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    quantize_record = quantize_run.record()
    with run.open(
        config=config,
        environment={"quantize_git_revision": quantize_record["git_revision"]},
    ):
        # Describe the checkpoint as the quantize run made it, and take the license of the base commit it quantized
        quantize_config = omegaconf.OmegaConf.load(quantize_run.dir / "config.yaml")
        base_commit = quantize_record["environment"]["base_commit"]
        card = model_card.variant_card(
            model=quantize_config.model,
            quantization=quantize_config.quantization,
            corpus=quantize_config.corpus,
            num_samples=quantize_config.num_samples,
            max_seq_length=quantize_config.max_seq_length,
            base_commit=base_commit,
            repo_id=config.hf_repo.repo_id,
        )
        license_path = hub.download_license(
            model_variants.WeightSource(
                repo_id=quantize_config.model.hf_id, revision=base_commit
            )
        )
        print(f"Uploading {model_variant.name} to {config.hf_repo.repo_id}")
        # Publish the checkpoint with its card and license to the variant's branch of the variants repo
        commit = hub.publish_variant(
            checkpoint_dir=pipeline.checkpoint_dir(quantize_run.dir),
            model_card=card,
            license_path=license_path,
            repo_id=config.hf_repo.repo_id,
            branch=model_variant.name,
        )

    print(f"Uploaded {model_variant.name} at commit {commit}")


if __name__ == "__main__":
    main()
