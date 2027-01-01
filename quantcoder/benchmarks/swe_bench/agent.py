import dataclasses
import pathlib
import subprocess
import sys
from typing import Any

import yaml

from quantcoder.benchmarks.swe_bench import tasks as swe_bench_tasks
from quantcoder.benchmarks.swe_bench import trajectories
from quantcoder.serving import server as vllm_server


@dataclasses.dataclass
class AgentSettings:
    """How mini-swe-agent is run.

    Attributes:
        base_config: The mini-swe-agent config the settings below are merged over.
        request_limit: The most model requests spent on one task.
        num_workers: The number of tasks solved at once.
        temperature: The sampling temperature of every request.
        top_p: The nucleus sampling threshold of every request.
    """

    base_config: str
    request_limit: int
    num_workers: int
    temperature: float
    top_p: float


def solve_tasks(
    *,
    agent: AgentSettings,
    tasks: swe_bench_tasks.TaskSet,
    endpoint: vllm_server.Endpoint,
    served_model_name: str,
    work_dir: pathlib.Path,
) -> int:
    """Run mini-swe-agent on every SWE-bench task with one served variant.

    Args:
        agent: The agent settings.
        tasks: The dataset the tasks are loaded from.
        endpoint: The server as the machine running the agent reaches it.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        work_dir: The run's directory, which receives the agent's config and the batch's output.

    Returns:
        int: The number of tasks that finished.
    """
    overrides_path = work_dir / "minisweagent.yaml"
    overrides_path.write_text(
        yaml.safe_dump(
            _agent_overrides(
                agent=agent,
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
            tasks.hf_id,
            "--split",
            tasks.split,
            "--config",
            agent.base_config,
            "--config",
            str(overrides_path),
            "--output",
            str(batch_dir(work_dir)),
            "--workers",
            str(agent.num_workers),
        ],
        check=True,
    )
    return len(trajectories.measure_trajectories(batch_dir(work_dir)))


def batch_dir(run_dir: pathlib.Path) -> pathlib.Path:
    """Return the batch's output directory inside a mini-swe-agent run.

    Args:
        run_dir: The directory of a mini-swe-agent run, finished or not.

    Returns:
        Path: The directory, with one subdirectory per task and the predictions.
    """
    return run_dir / "batch"


def predictions_path(run_dir: pathlib.Path) -> pathlib.Path:
    """Return the patches a mini-swe-agent run submitted, which the SWE-bench harness grades.

    Args:
        run_dir: The directory of a finished mini-swe-agent run.

    Returns:
        Path: The absolute path of the batch's `preds.json`.
    """
    return (batch_dir(run_dir) / "preds.json").resolve()


def _agent_overrides(
    *,
    agent: AgentSettings,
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
                "temperature": agent.temperature,
                "top_p": agent.top_p,
            },
            "cost_tracking": "ignore_errors",
        },
        "environment": {
            "environment_class": "singularity",
            "exec_args": ["--contain", "--cleanenv", "--no-home"],
        },
    }
