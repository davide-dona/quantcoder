import dataclasses
from importlib import metadata

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, model_variants
from quantcoder.benchmarks.livecodebench import answers as livecodebench_answers
from quantcoder.benchmarks.livecodebench import metrics as livecodebench_metrics
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.runs import pipeline


@dataclasses.dataclass
class LiveCodeBenchEvaluateConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    livecodebench_run: config_schemas.LiveCodeBenchRunConfig = omegaconf.MISSING
    problems: config_schemas.LiveCodeBenchProblemsConfig = omegaconf.MISSING
    num_test_processes: int = omegaconf.MISSING
    test_timeout_s: int = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="livecodebench_evaluate_schema", node=LiveCodeBenchEvaluateConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_evaluate",
)
def main(config: LiveCodeBenchEvaluateConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    run_kind = config.livecodebench_run.name
    run = pipeline.LIVECODEBENCH_EVALUATE.run_of(
        output_root=config.output_root, variant=model_variant, run_kind=run_kind
    )

    # Test the sampled answers, unless an earlier evaluation of this run already did
    if not run.is_finished:
        sample_run = pipeline.LIVECODEBENCH_SAMPLE.run_of(
            output_root=config.output_root, variant=model_variant, run_kind=run_kind
        )
        problems = livecodebench_problems.load_problems(config.problems)
        with run.open(
            config=config,
            environment={"livecodebench_version": metadata.version("livecodebench")},
        ) as work_dir:
            print(f"Testing the answers of {model_variant.name} ({run_kind})")
            # Run LiveCodeBench's tests on every answer, and save the answers with their results
            answers = livecodebench_answers.evaluate_answers(
                problems=problems,
                answers=livecodebench_answers.GeneratedAnswers.load(
                    sample_run.dir / livecodebench_answers.GeneratedAnswers.FILE_NAME
                ),
                num_processes=config.num_test_processes,
                timeout_s=config.test_timeout_s,
            )
            answers.save(work_dir / livecodebench_answers.Answers.FILE_NAME)

    # Compute the run's metrics from the tested answers, again on every evaluation
    answers = livecodebench_answers.Answers.load(
        run.dir / livecodebench_answers.Answers.FILE_NAME
    )
    problem_scores = livecodebench_metrics.ProblemScores.of(answers)
    run.save_derived(problem_scores)
    run.save_derived(
        livecodebench_metrics.LiveCodeBenchMetrics.of(
            answers=answers, problem_scores=problem_scores
        )
    )
    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
