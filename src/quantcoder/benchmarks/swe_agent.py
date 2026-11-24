import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from quantcoder.parquet import ParquetTable
from quantcoder.serving.usage_log import prompt_key

# SWE-agent's log lines start with Python logging's default `asctime`.
_LOG_TIME = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) ')


@dataclass(frozen=True, slots=True)
class AgentSettings:
    """The SWE-agent settings that are the same for every variant."""

    checkout: Path  # a checkout of SWE-agent at the installed commit, which holds its configs and tools
    base_config: str  # relative to the checkout, such as `config/default.yaml`
    subset: str
    split: str
    call_limit: int
    max_input_tokens: int
    max_output_tokens: int
    temperature: float
    top_p: float
    num_workers: int


class Trajectories(ParquetTable):
    """One row per SWE-bench task an agent ran, with how its workflow went."""

    COLUMNS = {
        'instance_id': 'string',
        'prompt_key': 'string',  # ties the task to its requests in the server's usage log
        'exit_status': 'string',
        'submitted': 'bool',  # whether the agent left a non-empty patch
        'steps': 'int64',  # actions the agent executed in the environment
        'malformed_tool_calls': 'int64',  # model responses SWE-agent could not parse into one valid tool call
        # executed actions identical to the action just before, apart from `submit`, which the
        # default config has the agent call twice: once for a review of its diff, once to confirm
        'repeated_actions': 'int64',
        'api_calls': 'int64',
        'wall_clock_s': 'float64',
        'environment_s': 'float64',  # time spent running actions in the task's container
    }


def agent_overrides(
    *, settings: AgentSettings, served_model_name: str, api_base: str, tokenizer_id: str
) -> dict[str, Any]:
    """Build the SWE-agent configuration that is merged over the base config to run one variant.

    The model is called through LiteLLM's `hosted_vllm` provider. LiteLLM cannot price a
    local model, so both cost limits are disabled and the call limit bounds each task.

    Args:
        settings: The agent settings.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        api_base: The server's OpenAI-compatible endpoint, as seen from the machine running the agent.
        tokenizer_id: The Hub id of the model's tokenizer.

    Returns:
        dict[str, Any]: The nested configuration, ready to be written as YAML.
    """
    return {
        'agent': {
            'model': {
                'name': f'hosted_vllm/{served_model_name}',
                'api_base': api_base,
                'api_key': 'EMPTY',
                'temperature': settings.temperature,
                'top_p': settings.top_p,
                'per_instance_call_limit': settings.call_limit,
                'per_instance_cost_limit': 0,
                'total_cost_limit': 0,
                'max_input_tokens': settings.max_input_tokens,
                'max_output_tokens': settings.max_output_tokens,
                # SWE-agent counts the prompt's tokens to stop before the context overflows.
                'custom_tokenizer': {'identifier': tokenizer_id},
            },
        },
        'instances': {'type': 'swe_bench', 'subset': settings.subset, 'split': settings.split},
        'num_workers': settings.num_workers,
    }


def run_batch_command(*, settings: AgentSettings, overrides_path: Path, output_dir: Path) -> list[str]:
    """Build the `sweagent run-batch` command line.

    A batch skips the tasks whose trajectory already has an exit status, so running the
    same command again resumes an interrupted run.

    Args:
        settings: The agent settings.
        overrides_path: The YAML file of `agent_overrides`.
        output_dir: The directory the trajectories and predictions are written to.

    Returns:
        list[str]: The arguments, starting with the executable.
    """
    return [
        'sweagent',
        'run-batch',
        '--config',
        str(settings.checkout / settings.base_config),
        '--config',
        str(overrides_path),
        '--output_dir',
        str(output_dir),
    ]


def checkout_environment(checkout: Path) -> dict[str, str]:
    """Return the environment variables that point an installed SWE-agent to its checkout.

    Args:
        checkout: The SWE-agent checkout.

    Returns:
        dict[str, str]: The variables to add to the environment of `sweagent`.
    """
    return {
        'SWE_AGENT_CONFIG_ROOT': str(checkout),
        'SWE_AGENT_CONFIG_DIR': str(checkout / 'config'),
        'SWE_AGENT_TOOLS_DIR': str(checkout / 'tools'),
        'SWE_AGENT_TRAJECTORY_DIR': str(checkout / 'trajectories'),
    }


def parse_trajectories(output_dir: Path) -> Trajectories:
    """Read every finished task of a `sweagent run-batch` output directory.

    Args:
        output_dir: The batch's output directory, with one subdirectory per task.

    Returns:
        Trajectories: One row per task whose trajectory has an exit status.
    """
    rows = []
    for trajectory_path in sorted(output_dir.glob('*/*.traj')):
        trajectory = json.loads(trajectory_path.read_text())
        if trajectory['info'].get('exit_status') is None:
            continue
        log_path = trajectory_path.with_name(f'{trajectory_path.stem}.info.log')
        rows.append(summarize_trajectory(trajectory, instance_id=trajectory_path.stem, info_log=log_path.read_text()))
    return Trajectories(pd.DataFrame(rows, columns=list(Trajectories.COLUMNS)))


def summarize_trajectory(trajectory: dict[str, Any], *, instance_id: str, info_log: str) -> dict[str, Any]:
    """Reduce one task's trajectory to a row of `Trajectories`.

    SWE-agent appends a step to the trajectory each time a model response cannot be parsed
    into one valid tool call, before asking the model again, and leaves its action empty.
    When a task ends in error, SWE-agent appends one last step with an empty action that
    only collects the patch. Every other step executed its action in the environment.

    Args:
        trajectory: The content of the task's `.traj` file.
        instance_id: The SWE-bench task.
        info_log: The content of the task's `.info.log` file, whose first and last lines
            bound the task's wall-clock time.

    Returns:
        dict[str, Any]: The task's row.
    """
    info = trajectory['info']
    steps = trajectory['trajectory']
    exit_status = info['exit_status']
    if steps and not steps[-1]['action'].strip() and exit_status != 'submitted':
        steps = steps[:-1]
    actions = [step['action'] for step in steps if step['action'].strip()]
    environment_s = sum(step['execution_time'] for step in steps)
    times = [
        datetime.strptime(match.group(1), '%Y-%m-%d %H:%M:%S,%f')
        for line in info_log.splitlines()
        if (match := _LOG_TIME.match(line))
    ]
    return {
        'instance_id': instance_id,
        'prompt_key': prompt_key(trajectory['history']),
        'exit_status': exit_status,
        'submitted': bool(info.get('submission')),
        'steps': len(actions),
        'malformed_tool_calls': len(steps) - len(actions),
        'repeated_actions': sum(
            previous == current and current.strip() != 'submit'
            for previous, current in zip(actions, actions[1:], strict=False)
        ),
        'api_calls': info['model_stats']['api_calls'],
        'wall_clock_s': (times[-1] - times[0]).total_seconds(),
        'environment_s': environment_s,
    }
