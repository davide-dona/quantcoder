import os
import pathlib
import subprocess
from typing import Any

import yaml

from quantcoder import config_schemas
from quantcoder.benchmarks.swe.solving import trajectory_stats as swe_trajectory_stats
from quantcoder.serving import server as vllm_server


def run_batch(
    *,
    agent: config_schemas.AgentConfig,
    swe_bench: config_schemas.SweBenchConfig,
    decoding: config_schemas.DecodingConfig,
    endpoint: config_schemas.EndpointConfig,
    context: config_schemas.ContextConfig,
    served_model_name: str,
    tokenizer_id: str,
    work_dir: pathlib.Path,
) -> int:
    """Run SWE-agent on every SWE-bench task with one served variant.

    A batch skips the tasks whose trajectory already has an exit status, so running it again
    in the same directory resumes an interrupted run.

    Args:
        agent: The agent settings.
        swe_bench: The dataset the tasks are loaded from.
        decoding: The decoding settings, of which the agent sends the temperature and top-p.
        endpoint: The server as the machine running the agent reaches it.
        context: The server's context length, which bounds each prompt with the output.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        tokenizer_id: The Hub id of the model's tokenizer.
        work_dir: The run's directory, which receives the agent's config and the batch's output.

    Returns:
        int: The number of tasks that finished, in this attempt or an earlier one.
    """
    overrides_path = work_dir / "sweagent.yaml"
    overrides_path.write_text(
        yaml.safe_dump(
            _agent_overrides(
                agent=agent,
                swe_bench=swe_bench,
                decoding=decoding,
                endpoint=endpoint,
                context=context,
                served_model_name=served_model_name,
                tokenizer_id=tokenizer_id,
            ),
            sort_keys=False,
        )
    )
    checkout = pathlib.Path(agent.checkout).resolve()
    subprocess.run(
        [
            "sweagent",
            "run-batch",
            "--config",
            str(checkout / agent.base_config),
            "--config",
            str(overrides_path),
            "--output_dir",
            str(batch_dir(work_dir)),
        ],
        check=True,
        env={
            **os.environ,
            "SWE_AGENT_CONFIG_ROOT": str(checkout),
            "SWE_AGENT_CONFIG_DIR": str(checkout / "config"),
            "SWE_AGENT_TOOLS_DIR": str(checkout / "tools"),
            "SWE_AGENT_TRAJECTORY_DIR": str(checkout / "trajectories"),
        },
    )
    return len(swe_trajectory_stats.finished_trajectories(batch_dir(work_dir)))


def batch_dir(run_dir: pathlib.Path) -> pathlib.Path:
    """Return the batch's output directory inside a SWE-agent run.

    Args:
        run_dir: The directory of a SWE-agent run, finished or not.

    Returns:
        Path: The directory, with one subdirectory per task and the predictions.
    """
    return run_dir / "batch"


def predictions_path(run_dir: pathlib.Path) -> pathlib.Path:
    """Return the patches a SWE-agent run submitted, which the SWE-bench harness evaluates.

    Args:
        run_dir: The directory of a finished SWE-agent run.

    Returns:
        Path: The absolute path of the batch's `preds.json`.
    """
    return (batch_dir(run_dir) / "preds.json").resolve()


def _agent_overrides(
    *,
    agent: config_schemas.AgentConfig,
    swe_bench: config_schemas.SweBenchConfig,
    decoding: config_schemas.DecodingConfig,
    endpoint: config_schemas.EndpointConfig,
    context: config_schemas.ContextConfig,
    served_model_name: str,
    tokenizer_id: str,
) -> dict[str, Any]:
    """Build the SWE-agent configuration that is merged over the base config to run one variant.

    The model is called through LiteLLM's `hosted_vllm` provider. LiteLLM cannot price a
    local model, so both cost limits are disabled and the call limit bounds each task.
    """
    return {
        "agent": {
            "model": {
                "name": f"hosted_vllm/{served_model_name}",
                "api_base": vllm_server.base_url(endpoint),
                "api_key": "EMPTY",
                "temperature": decoding.temperature,
                "top_p": decoding.top_p,
                "per_instance_call_limit": agent.call_limit,
                "per_instance_cost_limit": 0,
                "total_cost_limit": 0,
                "max_input_tokens": context.max_model_len - agent.max_output_tokens,
                "max_output_tokens": agent.max_output_tokens,
                # SWE-agent counts the prompt's tokens to stop before the context overflows.
                "custom_tokenizer": {"identifier": tokenizer_id},
            },
        },
        "instances": {
            "type": "swe_bench",
            # The dataset is named by its Hub id, the same one the harness evaluates against.
            "path_override": swe_bench.hf_id,
            "split": swe_bench.split,
        },
        "num_workers": agent.num_workers,
    }
