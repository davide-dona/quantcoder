import dataclasses
import datetime
import signal
import sys
from importlib import metadata

import hydra
import omegaconf
import torch
from hydra.core import config_store

from quantcoder import model_variants, runs, weights
from quantcoder.serving import memory_metrics, request_log
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class ServeConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    local_weights: bool
    vllm: vllm_server.VllmSettings
    endpoint: vllm_server.Endpoint
    startup_timeout_s: float


config_store.ConfigStore.instance().store(name="serve_schema", node=ServeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/serve")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: ServeConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant(
        base_model=config.model, quantization=config.quantization
    )
    # Get the variant's weights, from the Hub or from its local quantize run
    variant_weights = weights.VariantWeights.of(
        variant=model_variant, local=config.local_weights
    )
    # Create a new timestamped run for this server, with its record
    run_dir = runs.StageRun(
        stage=runs.Stage.SERVE,
        variant=model_variant,
        run_name=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
    ).create(
        config=config,
        environment={
            "weights_version": variant_weights.version,
            "vllm_version": metadata.version("vllm"),
            "gpus": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
        },
    )

    # Start the server, which appends every request to the run's request log
    with vllm_server.VllmServer.start(
        weights_dir=variant_weights.dir,
        served_model_name=model_variant.name,
        vllm=config.vllm,
        endpoint=config.endpoint,
        log_path=run_dir / "server.log",
        request_log_path=run_dir / request_log.Requests.FILE_NAME,
    ) as server:
        print(
            f"Serving {model_variant.name} at {config.endpoint.base_url}, log in {server.log_path}"
        )
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        server.wait_until_ready(config.startup_timeout_s)
        # Once loaded, save the memory the variant needs at the full context
        memory_metrics.MemoryMetrics.of(
            weights_dir=variant_weights.dir,
            loaded_weights_gib=server.read_loaded_weights_gib(),
            max_model_len=config.vllm.max_model_len,
        ).save(run_dir)
        print(f"Ready: {model_variant.name}")
        # Serve until the server is stopped
        exit_code = server.wait_until_exit()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
