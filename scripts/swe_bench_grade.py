import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import outputs, variants
from quantcoder.benchmarks.swe_bench import agent, grading, task_results, trajectories
from quantcoder.benchmarks.swe_bench import tasks as swe_bench_tasks
from quantcoder.serving import request_log


@dataclasses.dataclass
class SweBenchGradeConfig(variants.VariantConfig):
    swe_bench_tasks: swe_bench_tasks.TaskSet
    num_workers: int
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
    writer = outputs.OutputWriter(stage=outputs.Stage.SWE_BENCH_GRADE, config=config)
    if writer.is_already_saved():
        print(
            f"Already saved, skipping: {writer.dir} (move it away to run the stage again)"
        )
        return

    # Find the solve output whose patches and trajectories are graded
    solve_output = outputs.SavedOutput(
        stage=outputs.Stage.SWE_BENCH_SOLVE, variant=variant
    )
    # Download the tasks at their pinned commit
    tasks_dir = config.swe_bench_tasks.download()
    with writer.draft() as draft_dir:
        print(f"Grading the patches of {variant.name}")
        # Run the SWE-bench harness on the patches, which keeps its report in the draft directory
        grades = grading.grade_patches(
            tasks_dir=tasks_dir,
            split=config.swe_bench_tasks.split,
            predictions_path=agent.predictions_path(solve_output.dir),
            num_workers=config.num_workers,
            test_timeout_s=config.test_timeout_s,
            run_id=variant.name,
            output_dir=draft_dir,
        )
        # Find the servers of the variant that logged requests
        serve_outputs = outputs.SavedOutput.find(
            stage=outputs.Stage.SERVE,
            containing=request_log.Requests.FILE_NAME,
            variant=variant,
        )
        # Join each grade with the task's trajectory and its requests
        task_results.TaskResults.of(
            grades=grades,
            trajectories=trajectories.measure_trajectories(
                agent.batch_dir(solve_output.dir)
            ),
            requests=request_log.Requests.stack(
                [
                    request_log.Requests.load(serve_output.dir)
                    for serve_output in serve_outputs
                ]
            ),
        ).save(draft_dir)


if __name__ == "__main__":
    main()
