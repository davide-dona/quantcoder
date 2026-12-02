import dataclasses
from typing import Any

import omegaconf


@dataclasses.dataclass
class ModelConfig:
    name: str = omegaconf.MISSING
    hf_id: str = omegaconf.MISSING
    revision: str = omegaconf.MISSING


@dataclasses.dataclass
class QuantizationMethodConfig:
    name: str = omegaconf.MISSING
    ignore: list[str] = omegaconf.MISSING
    symmetric: bool | None = omegaconf.MISSING
    preparation: list[Any] = omegaconf.MISSING
    modifier: Any = omegaconf.MISSING


@dataclasses.dataclass
class QuantizationPrecisionConfig:
    bits: int | None = omegaconf.MISSING
    group_size: int | None = omegaconf.MISSING


@dataclasses.dataclass
class QuantizationConfig:
    method: QuantizationMethodConfig = omegaconf.MISSING
    precision: QuantizationPrecisionConfig = omegaconf.MISSING


@dataclasses.dataclass
class CorpusConfig:
    name: str = omegaconf.MISSING
    hf_id: str = omegaconf.MISSING
    revision: str = omegaconf.MISSING
    split_seed: int = omegaconf.MISSING
    heldout_size: int = omegaconf.MISSING


@dataclasses.dataclass
class HfRepoConfig:
    repo_id: str = omegaconf.MISSING


@dataclasses.dataclass
class EndpointConfig:
    host: str = omegaconf.MISSING
    port: int = omegaconf.MISSING


@dataclasses.dataclass
class ContextConfig:
    max_model_len: int = omegaconf.MISSING


@dataclasses.dataclass
class VllmConfig:
    gpu_memory_utilization: float = omegaconf.MISSING
    tensor_parallel_size: int = omegaconf.MISSING
    seed: int = omegaconf.MISSING
    tool_call_parser: str = omegaconf.MISSING
    enable_thinking: bool = omegaconf.MISSING


@dataclasses.dataclass
class DecodingConfig:
    name: str = omegaconf.MISSING
    temperature: float = omegaconf.MISSING
    top_p: float = omegaconf.MISSING
    top_k: int = omegaconf.MISSING
    min_p: float = omegaconf.MISSING
    presence_penalty: float = omegaconf.MISSING
    repetition_penalty: float = omegaconf.MISSING


@dataclasses.dataclass
class LiveCodeBenchRunConfig:
    name: str = omegaconf.MISSING
    num_responses: int = omegaconf.MISSING
    decoding: DecodingConfig = omegaconf.MISSING


@dataclasses.dataclass
class LiveCodeBenchProblemsConfig:
    hf_id: str = omegaconf.MISSING
    revision: str = omegaconf.MISSING
    start_date: str = omegaconf.MISSING
    end_date: str = omegaconf.MISSING


@dataclasses.dataclass
class SweBenchTasksConfig:
    hf_id: str = omegaconf.MISSING
    split: str = omegaconf.MISSING


@dataclasses.dataclass
class AgentConfig:
    checkout: str = omegaconf.MISSING
    base_config: str = omegaconf.MISSING
    call_limit: int = omegaconf.MISSING
    max_output_tokens: int = omegaconf.MISSING
    num_workers: int = omegaconf.MISSING


@dataclasses.dataclass
class BootstrapConfig:
    num_resamples: int = omegaconf.MISSING
    confidence: float = omegaconf.MISSING
    seed: int = omegaconf.MISSING


@dataclasses.dataclass
class VariantPairConfig:
    larger: str = omegaconf.MISSING
    smaller: str = omegaconf.MISSING


def check_complete(config: omegaconf.DictConfig) -> None:
    """Raise if any value of a stage's config is still missing, before the stage does any work.

    Hydra raises on a missing value only when it is read, which can be hours into a run.

    Args:
        config: The composed config of a stage.
    """
    missing = sorted(omegaconf.OmegaConf.missing_keys(config))
    if missing:
        raise ValueError(f"Missing config values: {', '.join(missing)}")
