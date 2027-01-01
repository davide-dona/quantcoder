import dataclasses
from importlib import metadata

import hydra
import omegaconf
import openai
from hydra.core import config_store

from quantcoder import model_variants, runs
from quantcoder.benchmarks.livecodebench import generation
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class LiveCodeBenchGenerateConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    endpoint: vllm_server.Endpoint = runs.execution_field()
    livecodebench_generation: generation.GenerationSetup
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
    generation_setup = config.livecodebench_generation
    # Skip the run if this variant already has one of this kind
    run = runs.StageRun(
        stage=runs.Stage.LIVECODEBENCH_GENERATE,
        variant=model_variant,
        run_name=generation_setup.name,
    )
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Load the problems of the date window, and a client of the variant's server
    problems = config.livecodebench_problems.load()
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
            f"{model_variant.name}: {len(problems)} problems x {generation_setup.num_generations} "
            f"generations ({generation_setup.name})"
        )
        # Ask the server for the generations for every problem, and save them ungraded
        generations = generation.generate_code(
            problems=problems,
            client=client,
            model=model_variant.name,
            decoding=generation_setup.decoding,
            max_output_tokens=config.max_output_tokens,
            num_generations=generation_setup.num_generations,
            seed=config.seed,
            num_workers=config.num_workers,
        )
        generations.save(work_dir)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
