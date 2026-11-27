import json
import signal
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import hydra
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

from quantcoder.config import (
    HfRepoConfig,
    ModelConfig,
    QuantizationConfig,
    ServingConfig,
)
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.runs import write_run_record
from quantcoder.serving.memory_footprint import MemoryFootprint
from quantcoder.serving.request_log import RequestLog
from quantcoder.serving.server import VllmServer


@dataclass
class ServeConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    serving: ServingConfig = MISSING
    session: str = MISSING
    startup_timeout_s: float = 1800
    output_root: str = "outputs"


ConfigStore.instance().store(name="serve_schema", node=ServeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/serve")
def main(config: ServeConfig) -> None:
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    vllm = config.serving.vllm
    source = model_variant.weight_source(
        base=WeightSource(repo_id=config.model.hf_id, revision=config.model.revision),
        hf_repo_id=config.hf_repo.repo_id,
    )
    weights_dir = download_weights(source)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = (
        Path(config.output_root)
        / "serve"
        / model_variant.name
        / config.session
        / run_id
    )
    run_dir.mkdir(parents=True)
    write_run_record(
        run_dir,
        stage="serve",
        resolved_config=OmegaConf.to_yaml(config, resolve=True),
        identity={**model_variant.identity(), "session": config.session},
        environment={
            "weights_repo": source.repo_id,
            "weights_commit": weights_dir.name,
            "vllm_version": version("vllm"),
            "gpus": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
            "tensor_parallel_size": vllm.tensor_parallel_size,
        },
    )

    with VllmServer.start(
        weights_dir=weights_dir,
        served_model_name=model_variant.name,
        vllm=vllm,
        log_path=run_dir / "server.log",
        request_log_path=run_dir / RequestLog.FILE_NAME,
    ) as server:
        print(
            f"Serving {model_variant.name} at {server.base_url}, log in {server.log_path}"
        )
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        server.wait_until_ready(config.startup_timeout_s)
        MemoryFootprint.of(
            loaded_weights_gib=server.read_loaded_weights_gib(),
            architecture=json.loads((weights_dir / "config.json").read_text())[
                "text_config"
            ],
            max_model_len=vllm.max_model_len,
        ).save(run_dir / MemoryFootprint.FILE_NAME)
        print(f"Ready: {model_variant.name}")
        exit_code = server.wait_until_exit()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
