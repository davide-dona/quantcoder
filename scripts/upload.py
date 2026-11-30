from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.config import (
    HfRepoConfig,
    ModelConfig,
    QuantizationConfig,
    check_complete,
)
from quantcoder.hub import publish_variant
from quantcoder.model_variants import ModelVariant
from quantcoder.runs.pipeline import QUANTIZE, UPLOAD, checkpoint_dir


@dataclass
class UploadConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="upload_schema", node=UploadConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/upload")
def main(config: UploadConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    # Find the quantize run that holds the checkpoint, and skip the variant if it is already uploaded
    quantize_run = QUANTIZE.run_of(
        output_root=config.output_root, variant=model_variant
    )
    run = UPLOAD.run_of(output_root=config.output_root, variant=model_variant)
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    with run.open(
        config=config,
        environment={"quantize_git_revision": quantize_run.record()["git_revision"]},
    ):
        print(f"Uploading {model_variant.name} to {config.hf_repo.repo_id}")
        # Publish the checkpoint to the variant's branch of the variants repo
        commit = publish_variant(
            checkpoint_dir=checkpoint_dir(quantize_run.dir),
            repo_id=config.hf_repo.repo_id,
            branch=model_variant.name,
        )

    print(f"Uploaded {model_variant.name} at commit {commit}")


if __name__ == "__main__":
    main()
