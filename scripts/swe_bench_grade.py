import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import runs, variants
from quantcoder.benchmarks.swe_bench import agent, grading, task_results, trajectories
from quantcoder.benchmarks.swe_bench import tasks as swe_bench_tasks
from quantcoder.serving import request_log


@dataclasses.dataclass
class SweBenchGradeConfig(variants.VariantConfig):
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
    variant = config.variant
    # Skip the variant if it is already graded
    run = runs.StageRun(stage=runs.Stage.SWE_BENCH_GRADE, variant=variant)
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Download the tasks at their pinned commit
    tasks_dir = config.swe_bench_tasks.download()
    # Find the solve run whose patches and trajectories are graded
    solve_run = runs.StageRun(stage=runs.Stage.SWE_BENCH_SOLVE, variant=variant)
    with run.open(config) as work_dir:
        print(f"Grading the patches of {variant.name}")
        # Run the SWE-bench harness on the patches, which keeps its report in the run
        grades = grading.grade_patches(
            tasks_dir=tasks_dir,
            split=config.swe_bench_tasks.split,
            predictions_path=agent.predictions_path(solve_run.dir),
            num_workers=config.num_workers,
            test_timeout_s=config.test_timeout_s,
            run_id=variant.name,
            work_dir=work_dir,
        )
        # Find the servers of the variant that logged requests
        serve_runs = runs.StageRun.find(
            stage=runs.Stage.SERVE,
            containing=request_log.Requests.FILE_NAME,
            variant=variant,
        )
        # Join each grade with the task's trajectory and its requests
        task_results.TaskResults.of(
            grades=grades,
            trajectories=trajectories.measure_trajectories(
                agent.batch_dir(solve_run.dir)
            ),
            requests=request_log.Requests.stack(
                [request_log.Requests.load(serve_run.dir) for serve_run in serve_runs]
            ),
        ).save(work_dir)


if __name__ == "__main__":
    main()
