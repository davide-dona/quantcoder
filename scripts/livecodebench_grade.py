import dataclasses
from importlib import metadata

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, model_variants
from quantcoder.benchmarks.livecodebench import problem_measures, response_grades
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.benchmarks.livecodebench import responses as livecodebench_responses
from quantcoder.runs import pipeline


@dataclasses.dataclass
class LiveCodeBenchGradeConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    livecodebench_run: config_schemas.LiveCodeBenchRunConfig = omegaconf.MISSING
    problems: config_schemas.LiveCodeBenchProblemsConfig = omegaconf.MISSING
    num_workers: int = omegaconf.MISSING
    test_timeout_s: int = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="livecodebench_grade_schema", node=LiveCodeBenchGradeConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_grade",
)
def main(config: LiveCodeBenchGradeConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    run_kind = config.livecodebench_run.name
    # Find the generate run whose responses are graded
    generate_run = pipeline.LIVECODEBENCH_GENERATE.run_of(
        output_root=config.output_root, variant=model_variant, run_kind=run_kind
    )
    run = pipeline.LIVECODEBENCH_GRADE.run_of(
        output_root=config.output_root, variant=model_variant, run_kind=run_kind
    )
    responses = livecodebench_responses.Responses.load(
        generate_run.dir / livecodebench_responses.Responses.FILE_NAME
    )

    # Grade the responses, unless an earlier grading of this run already did
    if not run.is_finished:
        problems = livecodebench_problems.load_problems(config.problems)
        with run.open(
            config=config,
            environment={"livecodebench_version": metadata.version("livecodebench")},
        ) as work_dir:
            print(f"Grading the responses of {model_variant.name} ({run_kind})")
            # Run LiveCodeBench's tests on every response, and save the grade of each
            grades = response_grades.grade_responses(
                problems=problems,
                responses=responses,
                num_workers=config.num_workers,
                test_timeout_s=config.test_timeout_s,
            )
            grades.save(work_dir / response_grades.ResponseGrades.FILE_NAME)

    # Measure every problem from its responses and their grades, again on every grading
    grades = response_grades.ResponseGrades.load(
        run.dir / response_grades.ResponseGrades.FILE_NAME
    )
    run.save_derived(
        problem_measures.ProblemMeasures.of(responses=responses, grades=grades)
    )
    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
