import os
import subprocess
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path

import hydra
import yaml
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from quantcoder.benchmarks.swe.agent import (
    agent_overrides,
    checkout_environment,
    run_batch_command,
)
from quantcoder.benchmarks.swe.trajectories import Trajectories, parse_trajectories
from quantcoder.config import (
    AgentConfig,
    ModelConfig,
    QuantizationConfig,
    ServingConfig,
)
from quantcoder.model_variants import ModelVariant
from quantcoder.runs import resume_run, write_run_record


@dataclass
class RunSweAgentConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    serving: ServingConfig = MISSING
    # The vLLM server as the agent's machine reaches it.
    api_base: str = "http://127.0.0.1:8000/v1"
    agent: AgentConfig = field(default_factory=AgentConfig)
    # The tasks of the subset. A batch with fewer finished tasks stays partial, to be resumed.
    num_tasks: int = 500
    output_root: str = "outputs"


ConfigStore.instance().store(name="swe_agent_schema", node=RunSweAgentConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/swe_agent")
def main(config: RunSweAgentConfig) -> None:
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    run_dir = Path(config.output_root) / "swe_agent" / model_variant.name
    if run_dir.exists():
        print(f"Already complete, skipping: {run_dir}")
        return

    with resume_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage="swe_agent",
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={
                "sweagent_version": version("sweagent"),
                "swe_rex_version": version("swe-rex"),
            },
        )
        overrides_path = work_dir / "sweagent.yaml"
        overrides = agent_overrides(
            agent=config.agent,
            decoding=config.serving.decoding,
            served_model_name=model_variant.name,
            api_base=config.api_base,
            tokenizer_id=config.model.hf_id,
        )
        overrides_path.write_text(yaml.safe_dump(overrides, sort_keys=False))
        command = run_batch_command(
            agent=config.agent,
            overrides_path=overrides_path,
            output_dir=work_dir / "trajectories",
        )
        print(
            f"Running SWE-agent with {model_variant.name} on SWE-bench {config.agent.subset}"
        )
        subprocess.run(
            command,
            check=True,
            env={**os.environ, **checkout_environment(config.agent.checkout)},
        )
        trajectories = parse_trajectories(work_dir / "trajectories")
        num_finished = len(trajectories.frame)
        if num_finished < config.num_tasks:
            raise RuntimeError(
                f"{num_finished} of {config.num_tasks} tasks finished; run again to resume"
            )
        trajectories.save(work_dir / Trajectories.FILE_NAME)

    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    main()
