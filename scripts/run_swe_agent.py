import os
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import hydra
import yaml
from hydra.utils import instantiate
from omegaconf import MISSING, OmegaConf

from quantcoder.benchmarks.swe_agent import (
    AgentSettings,
    agent_overrides,
    checkout_environment,
    parse_trajectories,
    run_batch_command,
)
from quantcoder.config import ModelConfig, ModelVariantConfig, QuantizationConfig, ServingConfig, store_stage_schema
from quantcoder.model_variants import ModelVariant
from quantcoder.runs import resume_run, write_run_record


@dataclass
class RunSweAgentConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    model_variant: ModelVariantConfig = MISSING
    serving: ServingConfig = MISSING
    # The vLLM server as the agent's machine reaches it.
    api_base: str = 'http://127.0.0.1:8000/v1'
    # A checkout of SWE-agent at the commit pinned in pyproject.toml.
    sweagent_checkout: str = MISSING
    base_config: str = 'config/default.yaml'
    subset: str = 'verified'
    split: str = 'test'
    call_limit: int = 100
    # The vLLM context is 65,536 tokens: the prompt and the answer share it.
    max_input_tokens: int = 57344
    max_output_tokens: int = 8192
    num_workers: int = 8
    # The tasks of the subset. A batch with fewer finished tasks stays partial, to be resumed.
    num_tasks: int = 500
    output_root: str = 'outputs'


store_stage_schema('swe_agent_schema', RunSweAgentConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/swe_agent')
def main(config: RunSweAgentConfig) -> None:
    model_variant: ModelVariant = instantiate(config.model_variant)
    run_dir = Path(config.output_root) / 'swe_agent' / model_variant.name
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return
    settings = AgentSettings(
        checkout=Path(config.sweagent_checkout).resolve(),
        base_config=config.base_config,
        subset=config.subset,
        split=config.split,
        call_limit=config.call_limit,
        max_input_tokens=config.max_input_tokens,
        max_output_tokens=config.max_output_tokens,
        temperature=config.serving.decoding.temperature,
        top_p=config.serving.decoding.top_p,
        num_workers=config.num_workers,
    )

    with resume_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='swe_agent',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={'sweagent_version': version('sweagent'), 'swe_rex_version': version('swe-rex')},
        )
        overrides_path = work_dir / 'sweagent.yaml'
        overrides = agent_overrides(
            settings=settings,
            served_model_name=model_variant.name,
            api_base=config.api_base,
            tokenizer_id=config.model.hf_id,
        )
        overrides_path.write_text(yaml.safe_dump(overrides, sort_keys=False))
        command = run_batch_command(
            settings=settings, overrides_path=overrides_path, output_dir=work_dir / 'trajectories'
        )
        print(f'Running SWE-agent with {model_variant.name} on SWE-bench {config.subset}')
        subprocess.run(command, check=True, env={**os.environ, **checkout_environment(settings.checkout)})
        num_finished = len(parse_trajectories(work_dir / 'trajectories').frame)
        if num_finished < config.num_tasks:
            raise RuntimeError(f'{num_finished} of {config.num_tasks} tasks finished; run again to resume')

    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
