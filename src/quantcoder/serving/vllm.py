import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from quantcoder.config import VllmConfig


def base_url(vllm: VllmConfig) -> str:
    """Return the OpenAI-compatible endpoint clients call.

    Args:
        vllm: The server settings.

    Returns:
        str: For example `http://127.0.0.1:8000/v1`.
    """
    return f'http://{vllm.host}:{vllm.port}/v1'


def vllm_command(*, weights_dir: Path, served_model_name: str, vllm: VllmConfig) -> list[str]:
    """Build the command line that serves one variant.

    The thinking mode is set as a default of the chat template, so every client gets the
    same mode without passing it. The model's own generation config is not loaded, so a
    decoding parameter a client leaves out takes vLLM's default rather than Qwen's.

    Args:
        weights_dir: The local snapshot of the variant's weights.
        served_model_name: The model name clients send, which is the variant's name.
        vllm: The server settings.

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
        vllm.host,
        '--port',
        str(vllm.port),
        '--max-model-len',
        str(vllm.max_model_len),
        '--gpu-memory-utilization',
        str(vllm.gpu_memory_utilization),
        '--tensor-parallel-size',
        str(vllm.tensor_parallel_size),
        '--seed',
        str(vllm.seed),
        '--language-model-only',
        '--generation-config',
        'vllm',
        '--enable-auto-tool-choice',
        '--tool-call-parser',
        vllm.tool_call_parser,
        '--default-chat-template-kwargs',
        json.dumps({'enable_thinking': vllm.enable_thinking}),
        '--middleware',
        'quantcoder.serving.request_log.RequestLogMiddleware',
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

