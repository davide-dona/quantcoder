from dataclasses import dataclass
from importlib.metadata import version

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.benchmarks.swe.grading.harness import grade_patches
from quantcoder.benchmarks.swe.grading.resolutions import Resolutions
from quantcoder.benchmarks.swe.metrics import SweMetrics, SweTasks
from quantcoder.benchmarks.swe.solving.agent import batch_dir, predictions_path
from quantcoder.benchmarks.swe.solving.trajectory_stats import read_trajectory_stats
from quantcoder.config import (
    ModelConfig,
    QuantizationConfig,
    SweBenchConfig,
    check_complete,
)
from quantcoder.model_variants import ModelVariant
from quantcoder.runs.pipeline import SERVE, SWE_EVALUATE, SWE_SOLVE
from quantcoder.serving.request_log import RequestLog


@dataclass
class SweEvaluateConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    swe_bench: SweBenchConfig = MISSING
    max_workers: int = MISSING
    timeout_s: int = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="swe_evaluate_schema", node=SweEvaluateConfig)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_evaluate"
)
def main(config: SweEvaluateConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    # Find the solve run whose patches and trajectories are evaluated
    solve_run = SWE_SOLVE.run_of(output_root=config.output_root, variant=model_variant)
    run = SWE_EVALUATE.run_of(output_root=config.output_root, variant=model_variant)

    # Grade the agent's patches, unless an earlier evaluation already did
    if not run.is_finished:
        with run.open(
            config=config, environment={"swebench_version": version("swebench")}
        ) as work_dir:
            print(f"Grading the patches of {model_variant.name}")
            # Run the SWE-bench harness on the patches, and save its verdict on every task
            resolutions = grade_patches(
                swe_bench=config.swe_bench,
                predictions_path=predictions_path(solve_run.dir),
                max_workers=config.max_workers,
                timeout_s=config.timeout_s,
                run_id=model_variant.name,
                work_dir=work_dir,
            )
            resolutions.save(work_dir / Resolutions.FILE_NAME)

    # Join each verdict with the task's trajectory and the requests the variant's servers logged, again on every evaluation
    tasks = SweTasks.of(
        resolutions=Resolutions.load(run.dir / Resolutions.FILE_NAME),
        trajectory_stats=read_trajectory_stats(batch_dir(solve_run.dir)),
        requests=RequestLog(
            SERVE.collect(
                output_root=config.output_root, table=RequestLog, variant=model_variant
            )
        ),
    )
    run.save_derived(tasks)
    # Compute the variant's metrics from its tasks
    run.save_derived(SweMetrics.of(tasks))
    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
