from dataclasses import dataclass
from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from quantcoder.config import HfRepoConfig, ModelConfig, QuantizationConfig
from quantcoder.hub import publish_variant
from quantcoder.model_variants import ModelVariant
from quantcoder.runs import open_run, read_run_record, write_json, write_run_record


@dataclass
class UploadConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    output_root: str = "outputs"


ConfigStore.instance().store(name="upload_schema", node=UploadConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/upload")
def main(config: UploadConfig) -> None:
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    quantize_dir = Path(config.output_root) / "quantize" / model_variant.name
    run_dir = Path(config.output_root) / "upload" / model_variant.name
    if run_dir.exists():
        print(f"Already complete, skipping: {run_dir}")
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage="upload",
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={
                "quantize_git_revision": read_run_record(quantize_dir)["git_revision"]
            },
        )
        print(f"Uploading {model_variant.name} to {config.hf_repo.repo_id}")
        commit = publish_variant(
            checkpoint_dir=quantize_dir / "checkpoint",
            repo_id=config.hf_repo.repo_id,
            branch=model_variant.name,
        )
        write_json(
            work_dir / "upload.json",
            {
                "repo_id": config.hf_repo.repo_id,
                "branch": model_variant.name,
                "commit": commit,
            },
        )

    print(f"Uploaded {model_variant.name} at commit {commit}")


if __name__ == "__main__":
    main()
