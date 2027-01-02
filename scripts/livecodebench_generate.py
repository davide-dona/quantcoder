import dataclasses

import hydra
import omegaconf
import openai
from hydra.core import config_store

from quantcoder import outputs, variants
from quantcoder.benchmarks.livecodebench import generation
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class LiveCodeBenchGenerateConfig(variants.VariantConfig):
    endpoint: vllm_server.Endpoint
    livecodebench_generation: generation.GenerationSetup
    livecodebench_problems: livecodebench_problems.ProblemSet
    max_output_tokens: int
    seed: int
    num_workers: int
    request_timeout_s: float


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
    variant = config.variant
    generation_setup = config.livecodebench_generation
    # Skip the variant if its generations of this setup are already saved
    writer = outputs.OutputWriter(
        stage=outputs.Stage.LIVECODEBENCH_GENERATE,
        config=config,
        output_name=generation_setup.name,
    )
    if writer.is_already_saved():
        print(
            f"Already saved, skipping: {writer.dir} (move it away to run the stage again)"
        )
        return

    # Load the problems of the date window, and a client of the variant's server
    problems = config.livecodebench_problems.load()
    client = openai.OpenAI(
        base_url=config.endpoint.base_url,
        api_key="EMPTY",
        timeout=config.request_timeout_s,
        max_retries=5,
    )

    with writer.draft() as draft_dir:
        print(
            f"{variant.name}: {len(problems)} problems x {generation_setup.num_generations} "
            f"generations ({generation_setup.name})"
        )
        # Ask the server for the generations for every problem, and save them ungraded
        generations = generation.generate_code(
            problems=problems,
            client=client,
            served_model_name=variant.name,
            decoding=generation_setup.decoding,
            max_output_tokens=config.max_output_tokens,
            num_generations=generation_setup.num_generations,
            seed=config.seed,
            num_workers=config.num_workers,
        )
        generations.save(draft_dir)


if __name__ == "__main__":
    main()
