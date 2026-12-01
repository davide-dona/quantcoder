from dataclasses import dataclass
from typing import Any

from omegaconf import MISSING, DictConfig, OmegaConf


@dataclass
class ModelConfig:
    name: str = MISSING
    hf_id: str = MISSING
    revision: str = MISSING


@dataclass
class QuantizationMethodConfig:
    name: str = MISSING
    ignore: list[str] = MISSING
    symmetric: bool | None = MISSING
    preparation: list[Any] = MISSING
    modifier: Any = MISSING


@dataclass
class QuantizationPrecisionConfig:
    bits: int | None = MISSING
    group_size: int | None = MISSING


@dataclass
class QuantizationConfig:
    method: QuantizationMethodConfig = MISSING
    precision: QuantizationPrecisionConfig = MISSING


@dataclass
class CorpusConfig:
    name: str = MISSING
    hf_id: str = MISSING
    revision: str = MISSING
    split_seed: int = MISSING
    heldout_size: int = MISSING


@dataclass
class HfRepoConfig:
    repo_id: str = MISSING


@dataclass
class EndpointConfig:
    host: str = MISSING
    port: int = MISSING


@dataclass
class ContextConfig:
    max_model_len: int = MISSING


@dataclass
class VllmConfig:
    gpu_memory_utilization: float = MISSING
    tensor_parallel_size: int = MISSING
    seed: int = MISSING
    tool_call_parser: str = MISSING
    enable_thinking: bool = MISSING


@dataclass
class DecodingConfig:
    name: str = MISSING
    temperature: float = MISSING
    top_p: float = MISSING
    top_k: int = MISSING
    min_p: float = MISSING
    presence_penalty: float = MISSING
    repetition_penalty: float = MISSING


@dataclass
class LiveCodeBenchRunConfig:
    name: str = MISSING
    num_samples: int = MISSING
    decoding: DecodingConfig = MISSING


@dataclass
class LiveCodeBenchProblemsConfig:
    hf_id: str = MISSING
    revision: str = MISSING
    start_date: str = MISSING
    end_date: str = MISSING


@dataclass
class SweBenchConfig:
    hf_id: str = MISSING
    split: str = MISSING


@dataclass
class AgentConfig:
    checkout: str = MISSING
    base_config: str = MISSING
    call_limit: int = MISSING
    max_output_tokens: int = MISSING
    num_workers: int = MISSING


@dataclass
class BootstrapConfig:
    num_resamples: int = MISSING
    confidence: float = MISSING
    seed: int = MISSING


def check_complete(config: DictConfig) -> None:
    """Raise if any value of a stage's config is still missing, before the stage does any work.

    Hydra raises on a missing value only when it is read, which can be hours into a run.

    Args:
        config: The composed config of a stage.
    """
    missing = sorted(OmegaConf.missing_keys(config))
    if missing:
        raise ValueError(f"Missing config values: {', '.join(missing)}")
