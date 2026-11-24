import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import MISSING, OmegaConf

from quantcoder.benchmarks.swebench import read_run_report
from quantcoder.config import ModelConfig, ModelVariantConfig, QuantizationConfig, store_stage_schema
from quantcoder.model_variants import ModelVariant
from quantcoder.runs import open_run, write_run_record


@dataclass
class EvaluateSweConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    model_variant: ModelVariantConfig = MISSING
    dataset_name: str = 'princeton-nlp/SWE-bench_Verified'
    split: str = 'test'
    max_workers: int = 8
    timeout_s: int = 1800
    output_root: str = 'outputs'


store_stage_schema('evaluate_swe_schema', EvaluateSweConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/evaluate_swe')
def main(config: EvaluateSweConfig) -> None:
    model_variant: ModelVariant = instantiate(config.model_variant)
    predictions_path = (
        Path(config.output_root) / 'swe_agent' / model_variant.name / 'trajectories' / 'preds.json'
    ).resolve()
    run_dir = Path(config.output_root) / 'evaluate_swe' / model_variant.name
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='evaluate_swe',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={'swebench_version': version('swebench')},
        )
        print(f'Evaluating the patches of {model_variant.name}')
        # The harness writes its logs and report under the working directory.
        subprocess.run(
            [
                sys.executable,
                '-m',
                'swebench.harness.run_evaluation',
                '--dataset_name',
                config.dataset_name,
                '--split',
                config.split,
                '--predictions_path',
                str(predictions_path),
                '--max_workers',
                str(config.max_workers),
                '--timeout',
                str(config.timeout_s),
                '--run_id',
                model_variant.name,
            ],
            check=True,
            cwd=work_dir,
        )
        resolutions = read_run_report(work_dir / 'logs' / 'evaluation' / model_variant.name / 'results.json')
        resolutions.save(work_dir / 'resolutions.parquet')

    print(f'Resolved: {resolutions.frame["resolved"].mean():.3f}')
    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
