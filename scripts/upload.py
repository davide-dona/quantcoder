import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, hub, model_variants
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

    with run.open(
        config=config,
        environment={"quantize_git_revision": quantize_run.record()["git_revision"]},
    ):
        print(f"Uploading {model_variant.name} to {config.hf_repo.repo_id}")
        # Publish the checkpoint to the variant's branch of the variants repo
        commit = hub.publish_variant(
            checkpoint_dir=pipeline.checkpoint_dir(quantize_run.dir),
            repo_id=config.hf_repo.repo_id,
            branch=model_variant.name,
        )

    print(f"Uploaded {model_variant.name} at commit {commit}")


if __name__ == "__main__":
    main()
