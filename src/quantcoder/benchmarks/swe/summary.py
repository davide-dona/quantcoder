import pandas as pd

from quantcoder.model_variants import ModelVariant

_IDENTITY_COLUMNS = list(ModelVariant.IDENTITY_COLUMNS)

# The per-task measures of how the agent worked, averaged over tasks.
_WORKFLOW_COLUMNS = [
    'steps',
    'malformed_tool_calls',
    'repeated_actions',
    'api_calls',
    'input_tokens',
    'output_tokens',
    'wall_clock_s',
    'environment_s',
    'model_s',
]


def summarize(resolutions: pd.DataFrame, trajectories: pd.DataFrame, requests: pd.DataFrame) -> pd.DataFrame:
    """Summarize the SWE-bench runs, one row per variant.

    Args:
        resolutions: The harness verdicts of every variant, with the variant's identity columns.
        trajectories: The agent trajectories of every variant, with the variant's identity columns.
        requests: The request log of the servers started for SWE-agent, with the variant's identity
            columns. Each request is tied to its task through `prompt_key`.

    Returns:
        pd.DataFrame: For each variant, the resolved rate and the mean of each workflow measure per
            task. Tokens and model time are summed over the task's requests as the server logged them.
    """
    resolved_rate = (
        resolutions.assign(resolved=resolutions['resolved'].astype(float))
        .groupby(_IDENTITY_COLUMNS, dropna=False)['resolved']
        .mean()
        .rename('resolved_rate')
        .reset_index()
    )
    per_task_requests = (
        requests.groupby(['variant', 'prompt_key'])
        .agg(
            input_tokens=('prompt_tokens', 'sum'),
            output_tokens=('completion_tokens', 'sum'),
            model_s=('latency_s', 'sum'),
        )
        .reset_index()
    )
    tasks = trajectories.merge(per_task_requests, on=['variant', 'prompt_key'], how='left')
    workflow = (
        tasks.groupby(_IDENTITY_COLUMNS, dropna=False)[_WORKFLOW_COLUMNS].mean().add_prefix('mean_').reset_index()
    )
    return resolved_rate.merge(workflow, on=_IDENTITY_COLUMNS, how='left')


def exit_status_shares(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Return the share of each SWE-agent exit status, one row per variant.

    Args:
        trajectories: The agent trajectories of every variant, with the variant's identity columns.

    Returns:
        pd.DataFrame: One column per exit status.
    """
    return pd.crosstab(
        [trajectories[column] for column in _IDENTITY_COLUMNS],
        trajectories['exit_status'],
        normalize='index',
        dropna=False,
    ).reset_index()
