import dataclasses

import datasets
import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import outputs, variants
from quantcoder.benchmarks.swe_bench import agent
from quantcoder.benchmarks.swe_bench import tasks as swe_bench_tasks
from quantcoder.serving import decoding as vllm_decoding
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class SweBenchSolveConfig(variants.VariantConfig):
    endpoint: vllm_server.Endpoint
    swe_bench_tasks: swe_bench_tasks.TaskSet
    agent: agent.AgentSettings
    decoding: vllm_decoding.Decoding
    num_workers: int


config_store.ConfigStore.instance().store(
    name="swe_bench_solve_schema", node=SweBenchSolveConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_bench_solve"
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: SweBenchSolveConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant = config.variant
    # Skip the variant if its batch already finished
    writer = outputs.OutputWriter(stage=outputs.Stage.SWE_BENCH_SOLVE, config=config)
    if writer.is_already_saved():
        print(
            f"Already saved, skipping: {writer.dir} (move it away to run the stage again)"
        )
        return

    # Download the tasks at their pinned commit
    tasks_dir = config.swe_bench_tasks.download()
    with writer.draft() as draft_dir:
        print(
            f"Running mini-swe-agent with {variant.name} on {config.swe_bench_tasks.hf_id}"
        )
        # Run mini-swe-agent on every task against the variant's server
        num_finished = agent.solve_tasks(
            agent=config.agent,
            decoding=config.decoding,
            tasks_dir=tasks_dir,
            split=config.swe_bench_tasks.split,
            endpoint=config.endpoint,
            served_model_name=variant.name,
            num_workers=config.num_workers,
            output_dir=draft_dir,
        )
        # Fail the run unless every task of the dataset finished
        num_tasks = len(
            datasets.load_dataset(
                str(tasks_dir),
                split=config.swe_bench_tasks.split,
            )
        )
        if num_finished < num_tasks:
            raise RuntimeError(f"{num_finished} of {num_tasks} tasks finished")


if __name__ == "__main__":
    main()
