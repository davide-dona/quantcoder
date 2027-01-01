import dataclasses
from importlib import metadata

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import model_variants, runs
from quantcoder.benchmarks.swe_bench import (
    agent,
    patch_grades,
    task_measures,
    trajectories,
)
from quantcoder.benchmarks.swe_bench import tasks as swe_bench_tasks
from quantcoder.serving import request_log


@dataclasses.dataclass
class SweBenchGradeConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    swe_bench_tasks: swe_bench_tasks.TaskSet
    num_workers: int = runs.execution_field()
    test_timeout_s: int


config_store.ConfigStore.instance().store(
    name="swe_bench_grade_schema", node=SweBenchGradeConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_bench_grade"
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: SweBenchGradeConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.of(
        base_model=config.model, quantization=config.quantization
    )
    # Skip the variant if it is already graded
    run = runs.StageRun(stage=runs.Stage.SWE_BENCH_GRADE, variant=model_variant)
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Download the tasks at their pinned commit
    tasks_dir = swe_bench_tasks.download_tasks(config.swe_bench_tasks)
    # Find the solve run whose patches and trajectories are graded
    solve_run = runs.StageRun(stage=runs.Stage.SWE_BENCH_SOLVE, variant=model_variant)
    with run.open(
        config=config,
        environment={"swebench_version": metadata.version("swebench")},
    ) as work_dir:
        print(f"Grading the patches of {model_variant.name}")
        # Run the SWE-bench harness on the patches, which keeps its report in the run
        grades = patch_grades.grade_patches(
            tasks_dir=tasks_dir,
            split=config.swe_bench_tasks.split,
            predictions_path=agent.predictions_path(solve_run.dir),
            num_workers=config.num_workers,
            test_timeout_s=config.test_timeout_s,
            run_id=model_variant.name,
            work_dir=work_dir,
        )
        # Join each grade with the task's trajectory and the requests the variant's servers logged
        task_measures.TaskMeasures.of(
            grades=grades,
            trajectories=trajectories.measure_trajectories(
                agent.batch_dir(solve_run.dir)
            ),
            requests=request_log.Requests(
                runs.collect(
                    stage=runs.Stage.SERVE,
                    table=request_log.Requests,
                    variant=model_variant,
                )
            ),
        ).save(work_dir)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
