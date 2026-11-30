import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

from quantcoder.config import (
    ChatTemplateConfig,
    ContextConfig,
    EndpointConfig,
    VllmConfig,
)
from quantcoder.serving.request_log import RequestLogMiddleware


def base_url(endpoint: EndpointConfig) -> str:
    """Return the OpenAI-compatible endpoint of the server.

    Args:
        endpoint: Where the server listens.

    Returns:
        str: The endpoint, such as `http://127.0.0.1:8000/v1`.
    """
    return f"{_root_url(endpoint)}/v1"


def _root_url(endpoint: EndpointConfig) -> str:
    """Return the server's address, such as `http://127.0.0.1:8000`."""
    return f"http://{endpoint.host}:{endpoint.port}"


@dataclass(frozen=True, slots=True)
class VllmServer:
    """A running vLLM server for one variant."""

    process: subprocess.Popen
    endpoint: EndpointConfig
    log_path: Path

    @classmethod
    def start(
        cls,
        *,
        weights_dir: Path,
        served_model_name: str,
        vllm: VllmConfig,
        endpoint: EndpointConfig,
        context: ContextConfig,
        chat_template: ChatTemplateConfig,
        log_path: Path,
        request_log_path: Path,
    ) -> Self:
        """Start a server that logs every chat completion.

        Args:
            weights_dir: The directory the model weights are in.
            served_model_name: The model name clients send.
            vllm: The server settings.
            endpoint: Where the server listens.
            context: The context length of every request.
            chat_template: The chat template settings every request is rendered with by default.
            log_path: The directory the server writes its stdout and stderr to.
            request_log_path: The JSONL file the server appends a row to for each request.

        Returns:
            Self: The server, still loading.
        """
        command = [
            "vllm",
            "serve",
            str(weights_dir),
            "--served-model-name",
            served_model_name,
            "--host",
            endpoint.host,
            "--port",
            str(endpoint.port),
            "--max-model-len",
            str(context.max_model_len),
            "--gpu-memory-utilization",
            str(vllm.gpu_memory_utilization),
            "--tensor-parallel-size",
            str(vllm.tensor_parallel_size),
            "--seed",
            str(vllm.seed),
            "--language-model-only",
            "--generation-config",
            "vllm",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            vllm.tool_call_parser,
            "--default-chat-template-kwargs",
            json.dumps({"enable_thinking": chat_template.enable_thinking}),
            "--middleware",
            f"{RequestLogMiddleware.__module__}.{RequestLogMiddleware.__qualname__}",
        ]
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    **RequestLogMiddleware.environment(request_log_path),
                },
            )
        return cls(process=process, endpoint=endpoint, log_path=log_path)

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible endpoint clients call."""
        return base_url(self.endpoint)

    def wait_until_ready(self, timeout_s: float) -> None:
        """Block until the server answers its health check.

        Args:
            timeout_s: How long to wait before giving up.
        """
        health_url = f"{_root_url(self.endpoint)}/health"
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited with code {self.process.returncode} before it was ready"
                )
            try:
                with urllib.request.urlopen(health_url, timeout=5) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError):
                pass
            time.sleep(5)
        raise TimeoutError(f"vLLM was not ready after {timeout_s:.0f}s")

    def read_loaded_weights_gib(self) -> float:
        """Return the weight memory in GiB, as reported by the server logs.

        Returns:
            float: The weight memory in GiB.
        """
        # Each GPU logs `Model loading took 1.23 GiB memory` for its shard.
        shards = re.findall(
            r"Model loading took ([0-9.]+) GiB memory", self.log_path.read_text()
        )
        if not shards:
            raise ValueError(f'{self.log_path} has no "Model loading took" line')
        return sum(float(shard) for shard in shards)

    def terminate(self) -> None:
        """Ask the server to shut down."""
        self.process.terminate()

    def wait_until_exit(self) -> int:
        """Block until the server exits.

        Returns:
            int: The server's exit code.
        """
        return self.process.wait()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self.process.poll() is None:
            self.terminate()
            self.wait_until_exit()
