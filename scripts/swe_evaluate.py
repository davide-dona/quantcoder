import dataclasses
from importlib import metadata

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, model_variants
from quantcoder.benchmarks.swe import metrics as swe_metrics
from quantcoder.benchmarks.swe.grading import harness
from quantcoder.benchmarks.swe.grading import resolutions as swe_resolutions
from quantcoder.benchmarks.swe.solving import agent
from quantcoder.benchmarks.swe.solving import trajectory_stats as swe_trajectory_stats
from quantcoder.runs import pipeline
from quantcoder.serving import request_log


@dataclasses.dataclass
class SweEvaluateConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    swe_bench: config_schemas.SweBenchConfig = omegaconf.MISSING
    max_workers: int = omegaconf.MISSING
    timeout_s: int = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="swe_evaluate_schema", node=SweEvaluateConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_evaluate"
)
def main(config: SweEvaluateConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    # Find the solve run whose patches and trajectories are evaluated
    solve_run = pipeline.SWE_SOLVE.run_of(
        output_root=config.output_root, variant=model_variant
    )
    run = pipeline.SWE_EVALUATE.run_of(
        output_root=config.output_root, variant=model_variant
    )

    # Grade the agent's patches, unless an earlier evaluation already did
    if not run.is_finished:
        with run.open(
            config=config,
            environment={"swebench_version": metadata.version("swebench")},
        ) as work_dir:
            print(f"Grading the patches of {model_variant.name}")
            # Run the SWE-bench harness on the patches, and save its verdict on every task
            resolutions = harness.grade_patches(
                swe_bench=config.swe_bench,
                predictions_path=agent.predictions_path(solve_run.dir),
                max_workers=config.max_workers,
                timeout_s=config.timeout_s,
                run_id=model_variant.name,
                work_dir=work_dir,
            )
            resolutions.save(work_dir / swe_resolutions.Resolutions.FILE_NAME)

    # Join each verdict with the task's trajectory and the requests the variant's servers logged, again on every evaluation
    tasks = swe_metrics.SweTasks.of(
        resolutions=swe_resolutions.Resolutions.load(
            run.dir / swe_resolutions.Resolutions.FILE_NAME
        ),
        trajectory_stats=swe_trajectory_stats.read_trajectory_stats(
            agent.batch_dir(solve_run.dir)
        ),
        requests=request_log.RequestLog(
            pipeline.SERVE.collect(
                output_root=config.output_root,
                table=request_log.RequestLog,
                variant=model_variant,
            )
        ),
    )
    run.save_derived(tasks)
    # Compute the variant's metrics from its tasks
    run.save_derived(swe_metrics.SweMetrics.of(tasks))
    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
