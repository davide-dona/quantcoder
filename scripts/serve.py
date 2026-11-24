import json
import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import MISSING, OmegaConf

from quantcoder.config import (
    HfRepoConfig,
    ModelConfig,
    ModelVariantConfig,
    QuantizationConfig,
    ServingConfig,
    store_stage_schema,
)
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.runs import write_json, write_run_record
from quantcoder.serving.memory import sequence_cache_bytes
from quantcoder.serving.usage_log import USAGE_LOG_ENV
from quantcoder.serving.vllm import ServerSettings, read_weight_memory_gib, vllm_command, wait_until_ready

_GIB = 1024**3


@dataclass
class ServeConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    model_variant: ModelVariantConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    serving: ServingConfig = MISSING
    session: str = MISSING
    startup_timeout_s: float = 1800
    # The key-value cache is kept in the model's dtype, as vLLM does by default.
    cache_dtype_bytes: int = 2
    output_root: str = 'outputs'


store_stage_schema('serve_schema', ServeConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/serve')
def main(config: ServeConfig) -> None:
    model_variant: ModelVariant = instantiate(config.model_variant)
    settings: ServerSettings = instantiate(config.serving.vllm)
    source = model_variant.weight_source(
        base=WeightSource(repo_id=config.model.hf_id, revision=config.model.revision),
        hf_repo_id=config.hf_repo.repo_id,
    )
    weights_dir = download_weights(source)
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S')
    run_dir = Path(config.output_root) / 'serve' / model_variant.name / config.session / run_id
    run_dir.mkdir(parents=True)
    write_run_record(
        run_dir,
        stage='serve',
        resolved_config=OmegaConf.to_yaml(config, resolve=True),
        identity={**model_variant.identity(), 'session': config.session},
        environment={
            'weights_repo': source.repo_id,
            'weights_commit': weights_dir.name,
            'vllm_version': version('vllm'),
            'gpus': [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())],
            'tensor_parallel_size': settings.tensor_parallel_size,
        },
    )

    log_path = run_dir / 'server.log'
    command = vllm_command(weights_dir=weights_dir, served_model_name=model_variant.name, settings=settings)
    print(f'Serving {model_variant.name} at {settings.base_url}, log in {log_path}')
    with log_path.open('w') as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env={**os.environ, USAGE_LOG_ENV: str((run_dir / 'requests.jsonl').resolve())},
        )
        signal.signal(signal.SIGTERM, lambda *_: process.terminate())
        wait_until_ready(base_url=settings.base_url, process=process, timeout_s=config.startup_timeout_s)

        text_config = json.loads((weights_dir / 'config.json').read_text())['text_config']
        cache_bytes = sequence_cache_bytes(
            text_config=text_config, context_length=settings.max_model_len, cache_dtype_bytes=config.cache_dtype_bytes
        )
        write_json(
            run_dir / 'memory.json',
            {
                'weight_gib': read_weight_memory_gib(log_path.read_text()),
                'cache_gib': cache_bytes / _GIB,
                'context_length': settings.max_model_len,
            },
        )
        print(f'Ready: {model_variant.name}')
        sys.exit(process.wait())


if __name__ == '__main__':
    main()
