import dataclasses
import pathlib
import subprocess
import sys
from typing import Any

import yaml

from quantcoder.benchmarks.swe_bench import trajectories
from quantcoder.serving import decoding as vllm_decoding
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class AgentSettings:
    """How mini-swe-agent is run.

    Attributes:
        base_config: The mini-swe-agent config the settings below are merged over.
        request_limit: The most model requests spent on one task.
    """

    base_config: str
    request_limit: int


def solve_tasks(
    *,
    agent: AgentSettings,
    decoding: vllm_decoding.Decoding,
    tasks_dir: pathlib.Path,
    split: str,
    endpoint: vllm_server.Endpoint,
    served_model_name: str,
    num_workers: int,
    output_dir: pathlib.Path,
) -> int:
    """Run mini-swe-agent on every SWE-bench task with one served variant.

    Args:
        agent: The agent settings.
        decoding: The decoding settings of every request.
        tasks_dir: The local copy of the dataset, as an absolute path.
        split: The split the tasks are in.
        endpoint: The server as the machine running the agent reaches it.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        num_workers: The number of tasks solved at once.
        output_dir: The output directory, which receives the agent's config and the batch's output.

    Returns:
        int: The number of tasks that finished.
    """
    overrides_path = output_dir / "minisweagent.yaml"
    overrides_path.write_text(
        yaml.safe_dump(
            _agent_overrides(
                agent=agent,
                decoding=decoding,
                endpoint=endpoint,
                served_model_name=served_model_name,
            ),
            sort_keys=False,
        )
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "minisweagent.run.benchmarks.swebench",
            "--subset",
            str(tasks_dir),
            "--split",
            split,
            "--config",
            agent.base_config,
            "--config",
            str(overrides_path),
            "--output",
            str(batch_dir(output_dir)),
            "--workers",
            str(num_workers),
        ],
        check=True,
    )
    return trajectories.count_finished(batch_dir(output_dir))


def batch_dir(output_dir: pathlib.Path) -> pathlib.Path:
    """Return where a solve output keeps the files of mini-swe-agent's batch.

    Args:
        output_dir: The directory of the solve output, finished or not.

    Returns:
        Path: The directory, with one subdirectory per task and the predictions.
    """
    return output_dir / "batch"


def predictions_path(output_dir: pathlib.Path) -> pathlib.Path:
    """Return the patches mini-swe-agent submitted, which the SWE-bench harness grades.

    Args:
        output_dir: The directory of the finished solve output.

    Returns:
        Path: The absolute path of the batch's `preds.json`.
    """
    return (batch_dir(output_dir) / "preds.json").resolve()


def _agent_overrides(
    *,
    agent: AgentSettings,
    decoding: vllm_decoding.Decoding,
    endpoint: vllm_server.Endpoint,
    served_model_name: str,
) -> dict[str, Any]:
    """Build the mini-swe-agent configuration that is merged over the base config to run one variant.

    Each task runs in a Singularity sandbox without `--fakeroot`.
    The model is called through LiteLLM's `hosted_vllm` provider. LiteLLM cannot price a
    local model, so cost tracking ignores it, the cost limit never triggers and the request limit bounds each task.
    """
    return {
        "agent": {"step_limit": agent.request_limit},
        "model": {
            "model_name": f"hosted_vllm/{served_model_name}",
            "model_kwargs": {
                "api_base": endpoint.base_url,
                "api_key": "EMPTY",
                **dataclasses.asdict(decoding),
            },
            "cost_tracking": "ignore_errors",
        },
        "environment": {
            "environment_class": "singularity",
            "exec_args": ["--contain", "--cleanenv", "--no-home"],
        },
    }
