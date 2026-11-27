import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from quantcoder.benchmarks.swe.harness import report_path, run_evaluation_command
from quantcoder.benchmarks.swe.resolutions import Resolutions, read_run_report
from quantcoder.config import ModelConfig, QuantizationConfig
from quantcoder.model_variants import ModelVariant
from quantcoder.runs import open_run, write_run_record


@dataclass
class SweHarnessConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    dataset_name: str = "princeton-nlp/SWE-bench_Verified"
    split: str = "test"
    max_workers: int = 8
    timeout_s: int = 1800
    output_root: str = "outputs"


ConfigStore.instance().store(name="swe_harness_schema", node=SweHarnessConfig)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_harness"
)
def main(config: SweHarnessConfig) -> None:
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    predictions_path = (
        Path(config.output_root)
        / "swe_agent"
        / model_variant.name
        / "trajectories"
        / "preds.json"
    ).resolve()
    run_dir = Path(config.output_root) / "swe_harness" / model_variant.name
    if run_dir.exists():
        print(f"Already complete, skipping: {run_dir}")
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage="swe_harness",
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={"swebench_version": version("swebench")},
        )
        print(f"Evaluating the patches of {model_variant.name}")
        subprocess.run(
            run_evaluation_command(
                dataset_name=config.dataset_name,
                split=config.split,
                predictions_path=predictions_path,
                max_workers=config.max_workers,
                timeout_s=config.timeout_s,
                run_id=model_variant.name,
            ),
            check=True,
            cwd=work_dir,
        )
        resolutions = read_run_report(
            report_path(work_dir=work_dir, run_id=model_variant.name)
        )
        resolutions.save(work_dir / Resolutions.FILE_NAME)

    print(f"Resolved: {resolutions.frame['resolved'].mean():.3f}")
    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
