from dataclasses import dataclass
from importlib.metadata import version

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from openai import OpenAI

from quantcoder.benchmarks.livecodebench.answers import GeneratedAnswers
from quantcoder.benchmarks.livecodebench.problems import load_problems
from quantcoder.benchmarks.livecodebench.sampling import sample_answers
from quantcoder.config import (
    EndpointConfig,
    LiveCodeBenchProblemsConfig,
    LiveCodeBenchRunConfig,
    ModelConfig,
    QuantizationConfig,
    check_complete,
)
from quantcoder.model_variants import ModelVariant
from quantcoder.progress import progress_printer
from quantcoder.runs.pipeline import LIVECODEBENCH_SAMPLE
from quantcoder.serving.server import base_url


@dataclass
class LiveCodeBenchSampleConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    endpoint: EndpointConfig = MISSING
    livecodebench_run: LiveCodeBenchRunConfig = MISSING
    problems: LiveCodeBenchProblemsConfig = MISSING
    max_tokens: int = MISSING
    seed: int = MISSING
    num_workers: int = MISSING
    request_timeout_s: float = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(
    name="livecodebench_sample_schema", node=LiveCodeBenchSampleConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_sample",
)
def main(config: LiveCodeBenchSampleConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    livecodebench_run = config.livecodebench_run
    # Skip the run if this variant already has one of this kind
    run = LIVECODEBENCH_SAMPLE.run_of(
        output_root=config.output_root,
        variant=model_variant,
        run_kind=livecodebench_run.name,
    )
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    # Load the problems of the date window, and a client of the variant's server
    problems = load_problems(config.problems)
    client = OpenAI(
        base_url=base_url(config.endpoint),
        api_key="EMPTY",
        timeout=config.request_timeout_s,
        max_retries=5,
    )

    with run.open(
        config=config,
        environment={"livecodebench_version": version("livecodebench")},
    ) as work_dir:
        print(
            f"{model_variant.name}: {len(problems)} problems x {livecodebench_run.num_samples} "
            f"samples ({livecodebench_run.name})"
        )
        # Sample the answers to every problem from the server, and save them untested
        generated = sample_answers(
            problems=problems,
            client=client,
            model=model_variant.name,
            decoding=livecodebench_run.decoding,
            max_tokens=config.max_tokens,
            num_samples=livecodebench_run.num_samples,
            seed=config.seed,
            num_workers=config.num_workers,
            on_answer=progress_printer(
                total=len(problems) * livecodebench_run.num_samples,
                every=500,
                noun="answers",
            ),
        )
        generated.save(work_dir / GeneratedAnswers.FILE_NAME)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
