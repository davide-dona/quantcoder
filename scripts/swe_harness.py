from dataclasses import dataclass
from importlib.metadata import version

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.benchmarks.swe.agent import predictions_path
from quantcoder.benchmarks.swe.harness import evaluate_patches
from quantcoder.benchmarks.swe.outcomes import Outcomes
from quantcoder.config import (
    ModelConfig,
    QuantizationConfig,
    SweBenchConfig,
    check_complete,
)
from quantcoder.model_variants import ModelVariant
from quantcoder.runs.pipeline import SWE_AGENT, SWE_HARNESS


@dataclass
class SweHarnessConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    swe_bench: SweBenchConfig = MISSING
    max_workers: int = MISSING
    timeout_s: int = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="swe_harness_schema", node=SweHarnessConfig)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/swe_harness"
)
def main(config: SweHarnessConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    # Find the agent run whose patches are evaluated, and skip the variant if they already are
    agent_run = SWE_AGENT.run_of(output_root=config.output_root, variant=model_variant)
    run = SWE_HARNESS.run_of(output_root=config.output_root, variant=model_variant)
    if run.is_finished:
        print(f"Already complete, skipping: {run.dir}")
        return

    with run.open(
        config=config, environment={"swebench_version": version("swebench")}
    ) as work_dir:
        print(f"Evaluating the patches of {model_variant.name}")
        # Run the SWE-bench harness on the patches, and save the outcome of every task
        outcomes = evaluate_patches(
            swe_bench=config.swe_bench,
            predictions_path=predictions_path(agent_run.dir),
            max_workers=config.max_workers,
            timeout_s=config.timeout_s,
            run_id=model_variant.name,
            work_dir=work_dir,
        )
        outcomes.save(work_dir / Outcomes.FILE_NAME)

    print(f"Run directory: {run.dir}")


if __name__ == "__main__":
    main()
