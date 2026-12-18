import pathlib
import subprocess
import sys
from typing import Any

import yaml

from quantcoder import config_schemas
from quantcoder.benchmarks.swe_bench import trajectory_measures
from quantcoder.serving import server as vllm_server


def solve_tasks(
    *,
    agent: config_schemas.AgentConfig,
    tasks: config_schemas.SweBenchTasksConfig,
    decoding: config_schemas.DecodingConfig,
    endpoint: config_schemas.EndpointConfig,
    served_model_name: str,
    work_dir: pathlib.Path,
) -> int:
    """Run mini-swe-agent on every SWE-bench task with one served variant.

    A batch skips the tasks already in its predictions, so running it again
    in the same directory resumes an interrupted run.

    Args:
        agent: The agent settings.
        tasks: The dataset the tasks are loaded from.
        decoding: The decoding settings, of which the agent sends the temperature and top-p.
        endpoint: The server as the machine running the agent reaches it.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        work_dir: The run's directory, which receives the agent's config and the batch's output.

    Returns:
        int: The number of tasks that finished, in this attempt or an earlier one.
    """
    overrides_path = work_dir / "minisweagent.yaml"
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
    return len(trajectory_measures.finished_trajectories(batch_dir(work_dir)))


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
    agent: config_schemas.AgentConfig,
    decoding: config_schemas.DecodingConfig,
    endpoint: config_schemas.EndpointConfig,
    served_model_name: str,
) -> dict[str, Any]:
    """Build the mini-swe-agent configuration that is merged over the base config to run one variant.

    Each task runs in a Singularity sandbox without `--fakeroot`, as on Leonardo, where the agent runs.
    The model is called through LiteLLM's `hosted_vllm` provider. LiteLLM cannot price a
    local model, so cost tracking ignores it, the cost limit never triggers and the request limit bounds each task.
    """
    return {
        "agent": {"step_limit": agent.request_limit},
        "model": {
            "model_name": f"hosted_vllm/{served_model_name}",
            "model_kwargs": {
                "api_base": vllm_server.base_url(endpoint),
                "api_key": "EMPTY",
                "temperature": decoding.temperature,
                "top_p": decoding.top_p,
            },
            "cost_tracking": "ignore_errors",
        },
        "environment": {
            "environment_class": "singularity",
            "exec_args": ["--contain", "--cleanenv", "--no-home"],
        },
    }
