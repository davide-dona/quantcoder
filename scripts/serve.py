import dataclasses
import signal
import sys
from importlib import metadata

import hydra
import omegaconf
import torch
from hydra.core import config_store

from quantcoder import config_schemas, hub, model_variants
from quantcoder.runs import pipeline
from quantcoder.serving import memory_footprint, request_log
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class ServeConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    hf_repo: config_schemas.HfRepoConfig = omegaconf.MISSING
    vllm: config_schemas.VllmConfig = omegaconf.MISSING
    endpoint: config_schemas.EndpointConfig = omegaconf.MISSING
    context: config_schemas.ContextConfig = omegaconf.MISSING
    startup_timeout_s: float = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(name="serve_schema", node=ServeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/serve")
def main(config: ServeConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    # Download the variant's weights: the official checkpoint for BF16, its branch otherwise
    weights_dir = hub.download_weights(
        model_variant.weight_source(
            base=model_variants.WeightSource.from_config(config.model),
            hf_repo_id=config.hf_repo.repo_id,
        )
    )
    # Create a new timestamped run for this server, with its record
    run_dir = pipeline.SERVE.run_of(
        output_root=config.output_root, variant=model_variant
    ).create(
        config=config,
        environment={
            "weights_commit": weights_dir.name,
            "vllm_version": metadata.version("vllm"),
            "gpus": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        },
    )

    # Start the server, which appends every request to the run's request log
    with vllm_server.VllmServer.start(
        weights_dir=weights_dir,
        served_model_name=model_variant.name,
        vllm=config.vllm,
        endpoint=config.endpoint,
        context=config.context,
        log_path=run_dir / "server.log",
        request_log_path=run_dir / request_log.RequestLog.FILE_NAME,
    ) as server:
        print(
            f"Serving {model_variant.name} at {server.base_url}, log in {server.log_path}"
        )
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        server.wait_until_ready(config.startup_timeout_s)
        # Once loaded, save the memory the variant needs at the full context
        memory_footprint.MemoryFootprint.of(
            weights_dir=weights_dir,
            loaded_weights_gib=server.read_loaded_weights_gib(),
            max_model_len=config.context.max_model_len,
        ).save(run_dir / memory_footprint.MemoryFootprint.FILE_NAME)
        print(f"Ready: {model_variant.name}")
        # Serve until the server is stopped
        exit_code = server.wait_until_exit()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
