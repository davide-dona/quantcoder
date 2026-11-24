from dataclasses import dataclass
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import MISSING, OmegaConf

from quantcoder.config import BaseModelConfig, QuantizationConfig, VariantConfig, VariantsRepoConfig, store_stage_schema
from quantcoder.hub import publish_variant
from quantcoder.runs import open_run, read_run_record, write_json, write_run_record
from quantcoder.variants import Variant


@dataclass
class UploadConfig:
    base_model: BaseModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    variant: VariantConfig = MISSING
    variants_repo: VariantsRepoConfig = MISSING
    output_root: str = 'outputs'


store_stage_schema('upload_schema', UploadConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/upload')
def main(config: UploadConfig) -> None:
    variant: Variant = instantiate(config.variant)
    quantize_dir = Path(config.output_root) / 'quantize' / variant.name
    run_dir = Path(config.output_root) / 'upload' / variant.name
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='upload',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=variant.identity(),
            environment={'quantize_git_revision': read_run_record(quantize_dir)['git_revision']},
        )
        print(f'Uploading {variant.name} to {config.variants_repo.repo_id}')
        commit = publish_variant(
            checkpoint_dir=quantize_dir / 'checkpoint', repo_id=config.variants_repo.repo_id, branch=variant.name
        )
        write_json(
            work_dir / 'upload.json',
            {'repo_id': config.variants_repo.repo_id, 'branch': variant.name, 'commit': commit},
        )

    print(f'Uploaded {variant.name} at commit {commit}')


if __name__ == '__main__':
    main()
