import dataclasses
import json
import os
import pathlib
import re
import subprocess
import time
import types
import urllib.error
import urllib.request
from typing import Self

from quantcoder.serving import request_log


@dataclasses.dataclass
class Endpoint:
    """Where clients reach the server."""

    host: str
    port: int

    @property
    def root_url(self) -> str:
        """The server's address, such as `http://127.0.0.1:8000`."""
        return f"http://{self.host}:{self.port}"

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible API of the server, such as `http://127.0.0.1:8000/v1`."""
        return f"{self.root_url}/v1"


@dataclasses.dataclass
class VllmSettings:
    """The vLLM settings every variant is served with.

    Attributes:
        max_model_len: The most tokens one request holds, prompt and output together.
        gpu_memory_utilization: The share of each GPU's memory vLLM may use.
        tensor_parallel_size: The number of GPUs the model is split over.
        seed: The server's default sampling seed.
        tool_call_parser: The vLLM parser that reads the model's tool calls.
        enable_thinking: Whether the chat template turns thinking on by default.
    """

    max_model_len: int
    gpu_memory_utilization: float
    tensor_parallel_size: int
    seed: int
    tool_call_parser: str
    enable_thinking: bool


@dataclasses.dataclass(frozen=True, slots=True)
class VllmServer:
    """A running vLLM server for one variant."""

    process: subprocess.Popen
    endpoint: Endpoint
    log_path: pathlib.Path

    @classmethod
    def start(
        cls,
        *,
        weights_dir: pathlib.Path,
        served_model_name: str,
        vllm: VllmSettings,
        endpoint: Endpoint,
        log_path: pathlib.Path,
        request_log_path: pathlib.Path,
    ) -> Self:
        """Start a server that logs every chat completion.

        Args:
            weights_dir: The directory the model weights are in.
            served_model_name: The model name clients send.
            vllm: The server settings.
            endpoint: Where the server listens.
            log_path: The file the server writes its stdout and stderr to.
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
            str(vllm.max_model_len),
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
            json.dumps({"enable_thinking": vllm.enable_thinking}),
            "--middleware",
            f"{request_log.RequestLogMiddleware.__module__}.{request_log.RequestLogMiddleware.__qualname__}",
        ]
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={
                    **os.environ,
                    **request_log.RequestLogMiddleware.environment(request_log_path),
                },
            )
        return cls(process=process, endpoint=endpoint, log_path=log_path)

    def wait_until_ready(self, timeout_s: float) -> None:
        """Block until the server answers its health check.

        Args:
            timeout_s: How long to wait before giving up.
        """
        health_url = f"{self.endpoint.root_url}/health"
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
        traceback: types.TracebackType | None,
    ) -> None:
        if self.process.poll() is None:
            self.terminate()
            self.wait_until_exit()
