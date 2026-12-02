import dataclasses
from importlib import metadata

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, model_variants
from quantcoder.benchmarks.swe_bench import (
    agent,
    patch_grades,
    task_measures,
    trajectory_measures,
)
from quantcoder.runs import pipeline
from quantcoder.serving import request_log


@dataclasses.dataclass
class SweBenchGradeConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    tasks: config_schemas.SweBenchTasksConfig = omegaconf.MISSING
    num_workers: int = omegaconf.MISSING
    test_timeout_s: int = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="swe_bench_grade_schema", node=SweBenchGradeConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_bench_grade"
)
def main(config: SweBenchGradeConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    # Find the solve run whose patches and trajectories are graded
    solve_run = pipeline.SWE_BENCH_SOLVE.run_of(
        output_root=config.output_root, variant=model_variant
    )
    run = pipeline.SWE_BENCH_GRADE.run_of(
        output_root=config.output_root, variant=model_variant
    )

    # Grade the agent's patches, unless an earlier grading already did
    if not run.is_finished:
        with run.open(
            config=config,
            environment={"swebench_version": metadata.version("swebench")},
        ) as work_dir:
            print(f"Grading the patches of {model_variant.name}")
            # Run the SWE-bench harness on the patches, and save the grade of every task
            grades = patch_grades.grade_patches(
                tasks=config.tasks,
                predictions_path=agent.predictions_path(solve_run.dir),
                num_workers=config.num_workers,
                test_timeout_s=config.test_timeout_s,
                run_id=model_variant.name,
                work_dir=work_dir,
            )
            grades.save(work_dir / patch_grades.PatchGrades.FILE_NAME)

    # Join each grade with the task's trajectory and the requests the variant's servers logged, again on every grading
    tasks = task_measures.TaskMeasures.of(
        grades=patch_grades.PatchGrades.load(
            run.dir / patch_grades.PatchGrades.FILE_NAME
        ),
        trajectories=trajectory_measures.read_trajectory_measures(
            agent.batch_dir(solve_run.dir)
        ),
        requests=request_log.Requests(
            pipeline.SERVE.collect(
                output_root=config.output_root,
                table=request_log.Requests,
                variant=model_variant,
            )
        ),
    )
    run.save_derived(tasks)
    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
