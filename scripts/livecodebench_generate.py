import dataclasses
from importlib import metadata

import hydra
import omegaconf
import openai
from hydra.core import config_store

from quantcoder import model_variants, runs
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.benchmarks.livecodebench import response_generation
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class LiveCodeBenchGenerateConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    endpoint: vllm_server.Endpoint = runs.execution_field()
    livecodebench_run: response_generation.LiveCodeBenchRun
    livecodebench_problems: livecodebench_problems.ProblemSet
    max_output_tokens: int
    seed: int
    num_workers: int = runs.execution_field()
    request_timeout_s: float = runs.execution_field()


config_store.ConfigStore.instance().store(
    name="livecodebench_generate_schema", node=LiveCodeBenchGenerateConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_generate",
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: LiveCodeBenchGenerateConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.of(
        base_model=config.model, quantization=config.quantization
    )
    livecodebench_run = config.livecodebench_run
    # Skip the run if this variant already has one of this kind
    run = runs.StageRun(
        stage=runs.Stage.LIVECODEBENCH_GENERATE,
        variant=model_variant,
        run_name=livecodebench_run.name,
    )
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Load the problems of the date window, and a client of the variant's server
    problems = livecodebench_problems.load_problems(config.livecodebench_problems)
    client = openai.OpenAI(
        base_url=config.endpoint.base_url,
        api_key="EMPTY",
        timeout=config.request_timeout_s,
        max_retries=5,
    )

    with run.open(
        config=config,
        environment={"livecodebench_version": metadata.version("livecodebench")},
    ) as work_dir:
        print(
            f"{model_variant.name}: {len(problems)} problems x {livecodebench_run.num_responses} "
            f"responses ({livecodebench_run.name})"
        )
        # Ask the server for the responses to every problem, and save them ungraded
        responses = response_generation.generate_responses(
            problems=problems,
            client=client,
            model=model_variant.name,
            decoding=livecodebench_run.decoding,
            max_output_tokens=config.max_output_tokens,
            num_responses=livecodebench_run.num_responses,
            seed=config.seed,
            num_workers=config.num_workers,
        )
        responses.save(work_dir)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
