from dataclasses import dataclass
from importlib.metadata import version

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.benchmarks.livecodebench.answers import (
    Answers,
    GeneratedAnswers,
    evaluate_answers,
)
from quantcoder.benchmarks.livecodebench.metrics import (
    LiveCodeBenchMetrics,
    ProblemScores,
)
from quantcoder.benchmarks.livecodebench.problems import load_problems
from quantcoder.config import (
    LiveCodeBenchProblemsConfig,
    LiveCodeBenchRunConfig,
    ModelConfig,
    QuantizationConfig,
    check_complete,
)
from quantcoder.model_variants import ModelVariant
from quantcoder.runs.pipeline import LIVECODEBENCH_EVALUATE, LIVECODEBENCH_SAMPLE


@dataclass
class LiveCodeBenchEvaluateConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    livecodebench_run: LiveCodeBenchRunConfig = MISSING
    problems: LiveCodeBenchProblemsConfig = MISSING
    num_test_processes: int = MISSING
    test_timeout_s: int = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(
    name="livecodebench_evaluate_schema", node=LiveCodeBenchEvaluateConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_evaluate",
)
def main(config: LiveCodeBenchEvaluateConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    run_kind = config.livecodebench_run.name
    run = LIVECODEBENCH_EVALUATE.run_of(
        output_root=config.output_root, variant=model_variant, run_kind=run_kind
    )

    # Test the sampled answers, unless an earlier evaluation of this run already did
    if not run.is_finished:
        sample_run = LIVECODEBENCH_SAMPLE.run_of(
            output_root=config.output_root, variant=model_variant, run_kind=run_kind
        )
        problems = load_problems(config.problems)
        with run.open(
            config=config,
            environment={"livecodebench_version": version("livecodebench")},
        ) as work_dir:
            print(f"Testing the answers of {model_variant.name} ({run_kind})")
            # Run LiveCodeBench's tests on every answer, and save the answers with their results
            answers = evaluate_answers(
                problems=problems,
                answers=GeneratedAnswers.load(
                    sample_run.dir / GeneratedAnswers.FILE_NAME
                ),
                num_processes=config.num_test_processes,
                timeout_s=config.test_timeout_s,
            )
            answers.save(work_dir / Answers.FILE_NAME)

    # Compute the run's metrics from the tested answers, again on every evaluation
    answers = Answers.load(run.dir / Answers.FILE_NAME)
    problem_scores = ProblemScores.of(answers)
    run.save_derived(problem_scores)
    run.save_derived(
        LiveCodeBenchMetrics.of(answers=answers, problem_scores=problem_scores)
    )
    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
