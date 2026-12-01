import dataclasses
from importlib import metadata

import hydra
import omegaconf
import openai
from hydra.core import config_store

from quantcoder import config_schemas, model_variants, progress
from quantcoder.benchmarks.livecodebench import answers as livecodebench_answers
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.benchmarks.livecodebench import sampling
from quantcoder.runs import pipeline
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class LiveCodeBenchSampleConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    endpoint: config_schemas.EndpointConfig = omegaconf.MISSING
    livecodebench_run: config_schemas.LiveCodeBenchRunConfig = omegaconf.MISSING
    problems: config_schemas.LiveCodeBenchProblemsConfig = omegaconf.MISSING
    max_tokens: int = omegaconf.MISSING
    seed: int = omegaconf.MISSING
    num_workers: int = omegaconf.MISSING
    request_timeout_s: float = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="livecodebench_sample_schema", node=LiveCodeBenchSampleConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_sample",
)
def main(config: LiveCodeBenchSampleConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    livecodebench_run = config.livecodebench_run
    # Skip the run if this variant already has one of this kind
    run = pipeline.LIVECODEBENCH_SAMPLE.run_of(
        output_root=config.output_root,
        variant=model_variant,
        run_kind=livecodebench_run.name,
    )
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    # Load the problems of the date window, and a client of the variant's server
    problems = livecodebench_problems.load_problems(config.problems)
    client = openai.OpenAI(
        base_url=vllm_server.base_url(config.endpoint),
        api_key="EMPTY",
        timeout=config.request_timeout_s,
        max_retries=5,
    )

    with run.open(
        config=config,
        environment={"livecodebench_version": metadata.version("livecodebench")},
    ) as work_dir:
        print(
            f"{model_variant.name}: {len(problems)} problems x {livecodebench_run.num_samples} "
            f"samples ({livecodebench_run.name})"
        )
        # Sample the answers to every problem from the server, and save them untested
        generated = sampling.sample_answers(
            problems=problems,
            client=client,
            model=model_variant.name,
            decoding=livecodebench_run.decoding,
            max_tokens=config.max_tokens,
            num_samples=livecodebench_run.num_samples,
            seed=config.seed,
            num_workers=config.num_workers,
            on_answer=progress.progress_printer(
                total=len(problems) * livecodebench_run.num_samples,
                every=500,
                noun="answers",
            ),
        )
        generated.save(work_dir / livecodebench_answers.GeneratedAnswers.FILE_NAME)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
