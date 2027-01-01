import dataclasses
from importlib import metadata

import datasets
import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import model_variants, runs
from quantcoder.benchmarks.swe_bench import agent
from quantcoder.benchmarks.swe_bench import tasks as swe_bench_tasks
from quantcoder.serving import decoding as vllm_decoding
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class SweBenchSolveConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    endpoint: vllm_server.Endpoint = runs.execution_field()
    swe_bench_tasks: swe_bench_tasks.TaskSet
    agent: agent.AgentSettings
    decoding: vllm_decoding.Decoding
    num_workers: int = runs.execution_field()


config_store.ConfigStore.instance().store(
    name="swe_bench_solve_schema", node=SweBenchSolveConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_bench_solve"
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: SweBenchSolveConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.of(
        base_model=config.model, quantization=config.quantization
    )
    # Skip the variant if its batch already finished
    run = runs.StageRun(stage=runs.Stage.SWE_BENCH_SOLVE, variant=model_variant)
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Download the tasks at their pinned commit
    tasks_dir = swe_bench_tasks.download_tasks(config.swe_bench_tasks)
    with run.open(
        config=config,
        environment={"mini_swe_agent_version": metadata.version("mini-swe-agent")},
    ) as work_dir:
        print(
            f"Running mini-swe-agent with {model_variant.name} on {config.swe_bench_tasks.hf_id}"
        )
        # Run mini-swe-agent on every task against the variant's server
        num_finished = agent.solve_tasks(
            agent=config.agent,
            decoding=config.decoding,
            tasks_dir=tasks_dir,
            split=config.swe_bench_tasks.split,
            endpoint=config.endpoint,
            served_model_name=model_variant.name,
            num_workers=config.num_workers,
            work_dir=work_dir,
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

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
