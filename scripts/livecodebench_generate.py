import dataclasses
from importlib import metadata

import hydra
import omegaconf
import openai
from hydra.core import config_store

from quantcoder import config_schemas, model_variants, progress
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.benchmarks.livecodebench import responses as livecodebench_responses
from quantcoder.runs import pipeline
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class LiveCodeBenchGenerateConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    endpoint: config_schemas.EndpointConfig = omegaconf.MISSING
    livecodebench_run: config_schemas.LiveCodeBenchRunConfig = omegaconf.MISSING
    problems: config_schemas.LiveCodeBenchProblemsConfig = omegaconf.MISSING
    max_output_tokens: int = omegaconf.MISSING
    seed: int = omegaconf.MISSING
    num_workers: int = omegaconf.MISSING
    request_timeout_s: float = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="livecodebench_generate_schema", node=LiveCodeBenchGenerateConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_generate",
)
def main(config: LiveCodeBenchGenerateConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    livecodebench_run = config.livecodebench_run
    # Skip the run if this variant already has one of this kind
    run = pipeline.LIVECODEBENCH_GENERATE.run_of(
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

    with run.resume(
        config=config,
        environment={"livecodebench_version": metadata.version("livecodebench")},
    ) as work_dir:
        print(
            f"{model_variant.name}: {len(problems)} problems x {livecodebench_run.num_responses} "
            f"responses ({livecodebench_run.name})"
        )
        # Ask the server for the responses to every problem, resuming a partial run, and save them ungraded
        num_finished = livecodebench_responses.generate_responses(
            problems=problems,
            client=client,
            model=model_variant.name,
            decoding=livecodebench_run.decoding,
            max_output_tokens=config.max_output_tokens,
            num_responses=livecodebench_run.num_responses,
            seed=config.seed,
            num_workers=config.num_workers,
            work_dir=work_dir,
            on_response=progress.progress_printer(
                total=len(problems) * livecodebench_run.num_responses,
                every=500,
                noun="responses",
            ),
        )
        # Keep the run partial until every response of every problem finished
        num_responses = len(problems) * livecodebench_run.num_responses
        if num_finished < num_responses:
            raise RuntimeError(
                f"{num_finished} of {num_responses} responses finished; run again to resume"
            )

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
