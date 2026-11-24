import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

_WEIGHT_MEMORY_LINE = re.compile(r'Model loading took ([0-9.]+) GiB memory')


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """The vLLM settings that are the same for every variant."""

    host: str
    port: int
    max_model_len: int
    gpu_memory_utilization: float
    tensor_parallel_size: int
    seed: int
    tool_call_parser: str
    enable_thinking: bool

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible endpoint clients call."""
        return f'http://{self.host}:{self.port}/v1'


def vllm_command(*, weights_dir: Path, served_model_name: str, settings: ServerSettings) -> list[str]:
    """Build the command line that serves one variant.

    The thinking mode is set as a default of the chat template, so every client gets the
    same mode without passing it. The model's own generation config is not loaded, so a
    decoding parameter a client leaves out takes vLLM's default rather than Qwen's.

    Args:
        weights_dir: The local snapshot of the variant's weights.
        served_model_name: The model name clients send, which is the variant's name.
        settings: The server settings.

    Returns:
        list[str]: The arguments of `vllm serve`, starting with the executable.
    """
    return [
        'vllm',
        'serve',
        str(weights_dir),
        '--served-model-name',
        served_model_name,
        '--host',
        settings.host,
        '--port',
        str(settings.port),
        '--max-model-len',
        str(settings.max_model_len),
        '--gpu-memory-utilization',
        str(settings.gpu_memory_utilization),
        '--tensor-parallel-size',
        str(settings.tensor_parallel_size),
        '--seed',
        str(settings.seed),
        '--language-model-only',
        '--generation-config',
        'vllm',
        '--enable-auto-tool-choice',
        '--tool-call-parser',
        settings.tool_call_parser,
        '--default-chat-template-kwargs',
        json.dumps({'enable_thinking': settings.enable_thinking}),
        '--middleware',
        'quantcoder.serving.usage_log.UsageLogMiddleware',
    ]


def wait_until_ready(*, base_url: str, process: subprocess.Popen, timeout_s: float) -> None:
    """Block until the server answers its health check.

    Args:
        base_url: The server's OpenAI-compatible endpoint.
        process: The server process, watched so that a crash during loading fails at once.
        timeout_s: How long to wait before giving up.
    """
    health_url = base_url.removesuffix('/v1') + '/health'
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'vLLM exited with code {process.returncode} before it was ready')
        try:
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(5)
    raise TimeoutError(f'vLLM was not ready after {timeout_s:.0f}s')


def read_weight_memory_gib(server_log: str) -> float:
    """Return the GPU memory the variant's weights took when vLLM loaded them.

    With tensor parallelism each worker logs the memory of its own shard, and the total is
    their sum.

    Args:
        server_log: The text vLLM wrote while starting.

    Returns:
        float: The weight memory in GiB, summed over the workers.
    """
    shards = [float(match) for match in _WEIGHT_MEMORY_LINE.findall(server_log)]
    if not shards:
        raise ValueError('The server log has no "Model loading took" line')
    return sum(shards)
