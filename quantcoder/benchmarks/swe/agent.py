from pathlib import Path
from typing import Any

from quantcoder.config import AgentConfig, DecodingConfig


def agent_overrides(
    *,
    agent: AgentConfig,
    decoding: DecodingConfig,
    served_model_name: str,
    api_base: str,
    tokenizer_id: str,
) -> dict[str, Any]:
    """Build the SWE-agent configuration that is merged over the base config to run one variant.

    The model is called through LiteLLM's `hosted_vllm` provider. LiteLLM cannot price a
    local model, so both cost limits are disabled and the call limit bounds each task.

    Args:
        agent: The agent settings.
        decoding: The decoding settings, of which the agent sends the temperature and top-p.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        api_base: The server's OpenAI-compatible endpoint, as seen from the machine running the agent.
        tokenizer_id: The Hub id of the model's tokenizer.

    Returns:
        dict[str, Any]: The nested configuration, ready to be written as YAML.
    """
    return {
        "agent": {
            "model": {
                "name": f"hosted_vllm/{served_model_name}",
                "api_base": api_base,
                "api_key": "EMPTY",
                "temperature": decoding.temperature,
                "top_p": decoding.top_p,
                "per_instance_call_limit": agent.call_limit,
                "per_instance_cost_limit": 0,
                "total_cost_limit": 0,
                "max_input_tokens": agent.max_input_tokens,
                "max_output_tokens": agent.max_output_tokens,
                # SWE-agent counts the prompt's tokens to stop before the context overflows.
                "custom_tokenizer": {"identifier": tokenizer_id},
            },
        },
        "instances": {
            "type": "swe_bench",
            "subset": agent.subset,
            "split": agent.split,
        },
        "num_workers": agent.num_workers,
    }


def run_batch_command(
    *, agent: AgentConfig, overrides_path: Path, output_dir: Path
) -> list[str]:
    """Build the `sweagent run-batch` command line.

    A batch skips the tasks whose trajectory already has an exit status, so running the
    same command again resumes an interrupted run.

    Args:
        agent: The agent settings.
        overrides_path: The YAML file of `agent_overrides`.
        output_dir: The directory the trajectories and predictions are written to.

    Returns:
        list[str]: The arguments, starting with the executable.
    """
    return [
        "sweagent",
        "run-batch",
        "--config",
        str(Path(agent.checkout).resolve() / agent.base_config),
        "--config",
        str(overrides_path),
        "--output_dir",
        str(output_dir),
    ]


def checkout_environment(checkout: str) -> dict[str, str]:
    """Return the environment variables that point an installed SWE-agent to its checkout.

    Args:
        checkout: The SWE-agent checkout.

    Returns:
        dict[str, str]: The variables to add to the environment of `sweagent`.
    """
    root = Path(checkout).resolve()
    return {
        "SWE_AGENT_CONFIG_ROOT": str(root),
        "SWE_AGENT_CONFIG_DIR": str(root / "config"),
        "SWE_AGENT_TOOLS_DIR": str(root / "tools"),
        "SWE_AGENT_TRAJECTORY_DIR": str(root / "trajectories"),
    }
