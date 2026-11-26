from dataclasses import dataclass, field
from typing import Any, Optional

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING


@dataclass
class ModelConfig:
    name: str = MISSING
    hf_id: str = MISSING
    revision: str = MISSING


@dataclass
class QuantizationMethodConfig:
    name: str = MISSING
    recipe: list[Any] = field(default_factory=list)


@dataclass
class QuantizationPrecisionConfig:
    bits: Optional[int] = None
    group_size: Optional[int] = None


@dataclass
class QuantizationLayersConfig:
    ignore: list[str] = MISSING


@dataclass
class QuantizationConfig:
    method: QuantizationMethodConfig = MISSING
    precision: QuantizationPrecisionConfig = MISSING
    layers: QuantizationLayersConfig = MISSING


@dataclass
class CalibrationDataConfig:
    name: str = MISSING
    hf_id: str = MISSING
    revision: str = MISSING
    split_seed: int = MISSING
    heldout_size: int = MISSING
    num_samples: int = MISSING
    max_seq_length: int = MISSING
    sample_seed: int = MISSING


@dataclass
class HfRepoConfig:
    repo_id: str = MISSING


@dataclass
class VllmConfig:
    host: str = MISSING
    port: int = MISSING
    max_model_len: int = MISSING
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
class ServingConfig:
    vllm: VllmConfig = MISSING
    decoding: DecodingConfig = MISSING


@dataclass
class LiveCodeBenchConfig:
    hf_id: str = MISSING
    revision: str = MISSING
    release_version: str = MISSING
    start_date: str = MISSING
    end_date: str = MISSING


@dataclass
class AgentConfig:
    checkout: str = MISSING
    base_config: str = 'config/default.yaml'
    subset: str = 'verified'
    split: str = 'test'
    call_limit: int = 100
    max_input_tokens: int = 57344
    max_output_tokens: int = 8192
    num_workers: int = 8


def store_stage_schema(name: str, node: type) -> None:
    """Register a stage's schema so that its YAML config can list it first in its defaults.

    Args:
        name: The name the YAML config lists, such as `quantize_schema`.
        node: The stage's schema dataclass.
    """
    ConfigStore.instance().store(name=name, node=node)
