import signal
import sys
from dataclasses import dataclass
from importlib.metadata import version

import hydra
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.config import (
    ChatTemplateConfig,
    ContextConfig,
    EndpointConfig,
    HfRepoConfig,
    ModelConfig,
    QuantizationConfig,
    VllmConfig,
    check_complete,
)
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.runs.pipeline import SERVE
from quantcoder.serving.memory_footprint import MemoryFootprint
from quantcoder.serving.request_log import RequestLog
from quantcoder.serving.server import VllmServer


@dataclass
class ServeConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    vllm: VllmConfig = MISSING
    endpoint: EndpointConfig = MISSING
    context: ContextConfig = MISSING
    chat_template: ChatTemplateConfig = MISSING
    startup_timeout_s: float = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="serve_schema", node=ServeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/serve")
def main(config: ServeConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    # Download the variant's weights: the official checkpoint for BF16, its branch otherwise
    weights_dir = download_weights(
        model_variant.weight_source(
            base=WeightSource.from_config(config.model),
            hf_repo_id=config.hf_repo.repo_id,
        )
    )
    # Create a new timestamped run for this server, with its record
    run_dir = SERVE.run_of(
        output_root=config.output_root, variant=model_variant
    ).create(
        config=config,
        environment={
            "weights_commit": weights_dir.name,
            "vllm_version": version("vllm"),
            "gpus": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        },
    )

    # Start the server, which appends every request to the run's request log
    with VllmServer.start(
        weights_dir=weights_dir,
        served_model_name=model_variant.name,
        vllm=config.vllm,
        endpoint=config.endpoint,
        context=config.context,
        chat_template=config.chat_template,
        log_path=run_dir / "server.log",
        request_log_path=run_dir / RequestLog.FILE_NAME,
    ) as server:
        print(
            f"Serving {model_variant.name} at {server.base_url}, log in {server.log_path}"
        )
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        server.wait_until_ready(config.startup_timeout_s)
        # Once loaded, save the memory the variant needs at the full context
        MemoryFootprint.of(
            weights_dir=weights_dir,
            loaded_weights_gib=server.read_loaded_weights_gib(),
            max_model_len=config.context.max_model_len,
        ).save(run_dir / MemoryFootprint.FILE_NAME)
        print(f"Ready: {model_variant.name}")
        # Serve until the server is stopped
        exit_code = server.wait_until_exit()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
