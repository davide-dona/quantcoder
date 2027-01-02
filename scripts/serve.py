import dataclasses
import datetime
import signal
import sys

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import outputs, variants
from quantcoder.checkpoints import hub, local
from quantcoder.serving import memory, request_log
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class ServeConfig(variants.VariantConfig):
    local_weights: bool
    vllm: vllm_server.VllmSettings
    endpoint: vllm_server.Endpoint
    startup_timeout_s: float


config_store.ConfigStore.instance().store(name="serve_schema", node=ServeConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/serve")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: ServeConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant = config.variant
    # Get the variant's checkpoint, from the Hub or from its local quantize output
    checkpoint_dir = (
        local.variant_checkpoint_dir(variant)
        if config.local_weights
        else hub.download_variant(variant)
    )
    # Create a new timestamped output directory for this server
    output_dir = outputs.OutputWriter(
        stage=outputs.Stage.SERVE,
        config=config,
        output_name=datetime.datetime.now().strftime("%Y%m%d-%H%M%S"),
    ).create()

    # Start the server, which appends every request to the request log in that directory
    with vllm_server.VllmServer.start(
        checkpoint_dir=checkpoint_dir,
        served_model_name=variant.name,
        vllm=config.vllm,
        endpoint=config.endpoint,
        log_path=output_dir / "server.log",
        request_log_path=output_dir / request_log.Requests.FILE_NAME,
    ) as server:
        print(
            f"Serving {variant.name} at {config.endpoint.base_url}, log in {server.log_path}"
        )
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        server.wait_until_ready(config.startup_timeout_s)
        # Once loaded, save the memory the variant needs at the full context
        memory.MemoryMetrics.of(
            checkpoint_dir=checkpoint_dir,
            loaded_weights_gib=server.read_loaded_weights_gib(),
            max_model_len=config.vllm.max_model_len,
        ).save(output_dir)
        print(f"Ready: {variant.name}")
        # Serve until the server is stopped
        exit_code = server.wait_until_exit()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
