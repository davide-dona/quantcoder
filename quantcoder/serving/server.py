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

from quantcoder.config import VllmConfig
from quantcoder.serving.request_log import RequestLogMiddleware


def base_url(vllm: VllmConfig) -> str:
    """Return the OpenAI-compatible endpoint of the server.

    Args:
        vllm: The server settings.

    Returns:
        str: The endpoint, such as `http://127.0.0.1:8000/v1`.
    """
    return f"http://{vllm.host}:{vllm.port}/v1"


@dataclass(frozen=True, slots=True)
class VllmServer:
    """A running vLLM server for one variant."""

    process: subprocess.Popen
    vllm: VllmConfig
    log_path: Path

    @classmethod
    def start(
        cls,
        *,
        weights_dir: Path,
        served_model_name: str,
        vllm: VllmConfig,
        log_path: Path,
        request_log_path: Path,
    ) -> Self:
        """Start a server that logs every chat completion.

        Args:
            weights_dir: The directory the model weights are in.
            served_model_name: The model name clients send.
            vllm: The server settings.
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
            vllm.host,
            "--port",
            str(vllm.port),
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
            f"{RequestLogMiddleware.__module__}.{RequestLogMiddleware.__qualname__}",
        ]
        # Start the server in a subprocess
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                # stdout and stderr are redirected to the log file
                stdout=log,
                stderr=subprocess.STDOUT,
                # Set the request log path in the environment so the middleware can find it
                env={
                    **os.environ,
                    **RequestLogMiddleware.environment(request_log_path),
                },
            )
        return cls(process=process, vllm=vllm, log_path=log_path)

    @property
    def base_url(self) -> str:
        """The OpenAI-compatible endpoint clients call."""
        return base_url(self.vllm)

    def wait_until_ready(self, timeout_s: float) -> None:
        """Block until the server answers its health check.

        Args:
            timeout_s: How long to wait before giving up.
        """
        health_url = f"http://{self.vllm.host}:{self.vllm.port}/health"
        deadline = time.monotonic() + timeout_s

        # Wait until the server answers its health check, or until the timeout expires
        while time.monotonic() < deadline:
            # Check if the process has exited before the server is ready
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"vLLM exited with code {self.process.returncode} before it was ready"
                )
            try:
                # Check the health endpoint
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
        # Look for lines like `Model loading took 1.23 GiB memory` in the log file and sum them up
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
