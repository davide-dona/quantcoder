import dataclasses
from importlib import metadata

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import model_variants, runs
from quantcoder.benchmarks.livecodebench import (
    problem_measures,
    response_generation,
    response_grading,
)
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.benchmarks.livecodebench import responses as livecodebench_responses


@dataclasses.dataclass
class LiveCodeBenchGradeConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    livecodebench_problems: livecodebench_problems.ProblemSet
    livecodebench_run: response_generation.LiveCodeBenchRun
    num_workers: int = runs.execution_field()
    test_timeout_s: int


config_store.ConfigStore.instance().store(
    name="livecodebench_grade_schema", node=LiveCodeBenchGradeConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_grade",
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: LiveCodeBenchGradeConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.of(
        base_model=config.model, quantization=config.quantization
    )
    # Skip the run if it is already graded
    run = runs.StageRun(
        stage=runs.Stage.LIVECODEBENCH_GRADE,
        variant=model_variant,
        run_name=config.livecodebench_run.name,
    )
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Find the generate run whose responses are graded
    generate_run = runs.StageRun(
        stage=runs.Stage.LIVECODEBENCH_GENERATE,
        variant=model_variant,
        run_name=config.livecodebench_run.name,
    )
    responses = livecodebench_responses.Responses.load(generate_run.dir)
    problems = livecodebench_problems.load_problems(config.livecodebench_problems)

    with run.open(
        config=config,
        environment={"livecodebench_version": metadata.version("livecodebench")},
    ) as work_dir:
        print(
            f"Grading the responses of {model_variant.name} ({config.livecodebench_run.name})"
        )
        # Run LiveCodeBench's tests on every response, and save the grade of each
        grades = response_grading.grade_responses(
            problems=problems,
            responses=responses,
            num_workers=config.num_workers,
            test_timeout_s=config.test_timeout_s,
        )
        grades.save(work_dir)
        # Measure every problem from its responses and their grades
        problem_measures.ProblemMeasures.of(responses=responses, grades=grades).save(
            work_dir
        )

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
