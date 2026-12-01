from dataclasses import dataclass
from importlib.metadata import version

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.benchmarks.swe.solving.agent import run_batch
from quantcoder.benchmarks.swe.solving.trajectory_stats import TrajectoryStats
from quantcoder.config import (
    AgentConfig,
    ContextConfig,
    DecodingConfig,
    EndpointConfig,
    ModelConfig,
    QuantizationConfig,
    SweBenchConfig,
    check_complete,
)
from quantcoder.model_variants import ModelVariant
from quantcoder.runs.pipeline import SWE_SOLVE


@dataclass
class SweSolveConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    decoding: DecodingConfig = MISSING
    endpoint: EndpointConfig = MISSING
    context: ContextConfig = MISSING
    swe_bench: SweBenchConfig = MISSING
    num_tasks: int = MISSING
    agent: AgentConfig = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="swe_solve_schema", node=SweSolveConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/swe_solve")
def main(config: SweSolveConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    # Skip the variant if its batch already finished
    run = SWE_SOLVE.run_of(output_root=config.output_root, variant=model_variant)
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    with run.resume(
        config=config,
        environment={
            "sweagent_version": version("sweagent"),
            "swe_rex_version": version("swe-rex"),
        },
    ) as work_dir:
        print(
            f"Running SWE-agent with {model_variant.name} on {config.swe_bench.hf_id}"
        )
        # Run SWE-agent on every task against the variant's server, resuming a partial batch
        trajectory_stats = run_batch(
            agent=config.agent,
            swe_bench=config.swe_bench,
            decoding=config.decoding,
            endpoint=config.endpoint,
            context=config.context,
            served_model_name=model_variant.name,
            tokenizer_id=config.model.hf_id,
            work_dir=work_dir,
        )
        # Keep the run partial until every task finished, then save the trajectory stats
        num_finished = len(trajectory_stats.frame)
        if num_finished < config.num_tasks:
            raise RuntimeError(
                f"{num_finished} of {config.num_tasks} tasks finished; run again to resume"
            )
        trajectory_stats.save(work_dir / TrajectoryStats.FILE_NAME)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
