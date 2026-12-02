import dataclasses
from importlib import metadata

import datasets
import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas, model_variants
from quantcoder.benchmarks.swe_bench import agent
from quantcoder.runs import pipeline


@dataclasses.dataclass
class SweBenchSolveConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    decoding: config_schemas.DecodingConfig = omegaconf.MISSING
    endpoint: config_schemas.EndpointConfig = omegaconf.MISSING
    context: config_schemas.ContextConfig = omegaconf.MISSING
    tasks: config_schemas.SweBenchTasksConfig = omegaconf.MISSING
    agent: config_schemas.AgentConfig = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="swe_bench_solve_schema", node=SweBenchSolveConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_bench_solve"
)
def main(config: SweBenchSolveConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    # Skip the variant if its batch already finished
    run = pipeline.SWE_BENCH_SOLVE.run_of(
        output_root=config.output_root, variant=model_variant
    )
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    with run.resume(
        config=config,
        environment={
            "sweagent_version": metadata.version("sweagent"),
            "swe_rex_version": metadata.version("swe-rex"),
        },
    ) as work_dir:
        print(f"Running SWE-agent with {model_variant.name} on {config.tasks.hf_id}")
        # Run SWE-agent on every task against the variant's server, resuming a partial batch
        num_finished = agent.solve_tasks(
            agent=config.agent,
            tasks=config.tasks,
            decoding=config.decoding,
            endpoint=config.endpoint,
            context=config.context,
            served_model_name=model_variant.name,
            tokenizer_id=config.model.hf_id,
            work_dir=work_dir,
        )
        # Keep the run partial until every task of the dataset finished
        num_tasks = len(
            datasets.load_dataset(config.tasks.hf_id, split=config.tasks.split)
        )
        if num_finished < num_tasks:
            raise RuntimeError(
                f"{num_finished} of {num_tasks} tasks finished; run again to resume"
            )

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
