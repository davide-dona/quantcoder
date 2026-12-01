import pandas as pd

from quantcoder.model_variants import ModelVariant

# The per-task measures of how the agent worked, averaged over tasks.
_WORKFLOW_COLUMNS = [
    "steps",
    "malformed_tool_calls",
    "repeated_actions",
    "api_calls",
    "input_tokens",
    "output_tokens",
    "wall_clock_s",
    "environment_s",
    "model_s",
]


def summarize(
    *, resolutions: pd.DataFrame, trajectory_stats: pd.DataFrame, requests: pd.DataFrame
) -> pd.DataFrame:
    """Summarize the SWE-bench runs, one row per variant.

    Args:
        resolutions: The harness's resolutions of every variant, with the variant's identity columns.
        trajectory_stats: The agent's trajectory stats of every variant, with the variant's identity columns.
        requests: The request logs of every server, with the variant's identity columns. Each
            request is tied to its task through `prompt_key`, so requests of other clients match no task.

    Returns:
        pd.DataFrame: For each variant, its identity, the resolved rate and the mean of each
            workflow measure per task, each named with the `swe_` prefix. Tokens and model time are
            summed over the task's requests as the server logged them.
    """
    identity_columns = list(ModelVariant.IDENTITY_COLUMNS)
    resolved_rate = (
        resolutions.assign(resolved=resolutions["resolved"].astype(float))
        .groupby(identity_columns, dropna=False)["resolved"]
        .mean()
        .rename("swe_resolved_rate")
        .reset_index()
    )
    per_task_requests = (
        requests.groupby(["variant", "prompt_key"])
        .agg(
            input_tokens=("prompt_tokens", "sum"),
            output_tokens=("completion_tokens", "sum"),
            model_s=("latency_s", "sum"),
        )
        .reset_index()
    )
    tasks = trajectory_stats.merge(
        per_task_requests, on=["variant", "prompt_key"], how="left"
    )
    workflow_means = (
        tasks.groupby(identity_columns, dropna=False)[_WORKFLOW_COLUMNS]
        .mean()
        .add_prefix("swe_")
        .reset_index()
    )
    return resolved_rate.merge(workflow_means, on=identity_columns, how="left")
