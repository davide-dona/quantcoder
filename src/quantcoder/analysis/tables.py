import math

import numpy as np
import pandas as pd

from quantcoder.analysis.metrics import count_flips, pass_at_k
from quantcoder.analysis.statistics import mcnemar_exact, paired_bootstrap_interval
from quantcoder.model_variants import BASELINE_METHOD

_VARIANT_COLUMNS = ['variant', 'base_model', 'quantization_method', 'bits']


def livecodebench_summary(
    generations: pd.DataFrame, *, ks: list[int], num_resamples: int, confidence: float, generator: np.random.Generator
) -> pd.DataFrame:
    """Summarize the sampled LiveCodeBench runs, one row per variant.

    Args:
        generations: The sampled answers of every variant, with the sweep's identity columns.
        ks: The k of each pass@k.
        num_resamples: The bootstrap resamples of the interval on the difference to the baseline.
        confidence: The coverage of that interval.
        generator: The random generator of the bootstrap.

    Returns:
        pd.DataFrame: For each variant, the mean pass@k, the pass@1 difference to its model's
            BF16 with its interval, the mean output tokens, and the share of each failure type.
    """
    per_problem = (
        generations.groupby([*_VARIANT_COLUMNS, 'question_id'], dropna=False)
        .agg(num_samples=('passed', 'size'), num_correct=('passed', 'sum'))
        .reset_index()
    )
    for k in ks:
        per_problem[f'pass@{k}'] = pass_at_k(
            num_samples=per_problem['num_samples'].to_numpy(), num_correct=per_problem['num_correct'].to_numpy(), k=k
        )
    summary = per_problem.groupby(_VARIANT_COLUMNS, dropna=False)[[f'pass@{k}' for k in ks]].mean().reset_index()
    differences = _differences_to_baseline(
        per_problem,
        task_column='question_id',
        value_column='pass@1',
        num_resamples=num_resamples,
        confidence=confidence,
        generator=generator,
    )
    answers = (
        generations.groupby(_VARIANT_COLUMNS, dropna=False)
        .agg(
            mean_output_tokens=('completion_tokens', 'mean'), mean_output_chars=('output', lambda s: s.str.len().mean())
        )
        .reset_index()
    )
    failures = (
        pd.crosstab(
            [generations[column] for column in _VARIANT_COLUMNS],
            generations['failure_type'],
            normalize='index',
            dropna=False,
        )
        .add_prefix('share_')
        .reset_index()
    )
    return (
        summary.merge(differences, on='variant', how='left')
        .merge(answers, on=_VARIANT_COLUMNS)
        .merge(failures, on=_VARIANT_COLUMNS)
    )


def swe_summary(
    resolutions: pd.DataFrame,
    trajectories: pd.DataFrame,
    requests: pd.DataFrame,
    *,
    num_resamples: int,
    confidence: float,
    generator: np.random.Generator,
) -> pd.DataFrame:
    """Summarize the SWE-bench runs, one row per variant.

    Args:
        resolutions: The harness verdicts of every variant, with the sweep's identity columns.
        trajectories: The agent trajectories of every variant, with the sweep's identity columns.
        requests: The request log of the servers started for SWE-agent, with the sweep's identity
            columns. Each request is tied to its task through `prompt_key`.
        num_resamples: The bootstrap resamples of the interval on the difference to the baseline.
        confidence: The coverage of that interval.
        generator: The random generator of the bootstrap.

    Returns:
        pd.DataFrame: For each variant, the resolved rate, its difference to its base model's BF16
            with its interval, and the mean of each workflow measure per task. Tokens and model
            time are summed over the task's requests as the server logged them.
    """
    resolved = resolutions.assign(resolved=resolutions['resolved'].astype(float))
    summary = resolved.groupby(_VARIANT_COLUMNS, dropna=False)['resolved'].mean().rename('resolved_rate').reset_index()
    differences = _differences_to_baseline(
        resolved,
        task_column='instance_id',
        value_column='resolved',
        num_resamples=num_resamples,
        confidence=confidence,
        generator=generator,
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
    workflow_columns = [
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
    workflow = tasks.groupby(_VARIANT_COLUMNS, dropna=False)[workflow_columns].mean().add_prefix('mean_').reset_index()
    return summary.merge(differences, on='variant', how='left').merge(workflow, on=_VARIANT_COLUMNS, how='left')


def exit_status_shares(trajectories: pd.DataFrame) -> pd.DataFrame:
    """Return the share of each SWE-agent exit status, one row per variant.

    Args:
        trajectories: The agent trajectories of every variant, with the sweep's identity columns.

    Returns:
        pd.DataFrame: One column per exit status.
    """
    return pd.crosstab(
        [trajectories[column] for column in _VARIANT_COLUMNS],
        trajectories['exit_status'],
        normalize='index',
        dropna=False,
    ).reset_index()


def flip_summary(per_task: pd.DataFrame, *, task_column: str) -> pd.DataFrame:
    """Count, for each variant, the tasks whose verdict differs from its base model's BF16 run.

    Args:
        per_task: One row per variant and task, with the identity columns, `task_column` and `passed`.
        task_column: The column that names the task.

    Returns:
        pd.DataFrame: For each quantized variant, the flips in each direction, their rate, and
            the exact McNemar p-value.
    """
    rows = []
    for (variant, base_model, quantization_method, bits), frame in per_task.groupby(_VARIANT_COLUMNS, dropna=False):
        if quantization_method == BASELINE_METHOD:
            continue
        baseline = per_task[
            (per_task['base_model'] == base_model) & (per_task['quantization_method'] == BASELINE_METHOD)
        ]
        baseline_passed = baseline.set_index(task_column)['passed']
        variant_passed = frame.set_index(task_column)['passed']
        flips = count_flips(baseline_passed=baseline_passed, variant_passed=variant_passed)
        aligned_baseline, aligned_variant = baseline_passed.align(variant_passed, join='inner')
        rows.append(
            {
                'variant': variant,
                'base_model': base_model,
                'quantization_method': quantization_method,
                'bits': bits,
                'num_tasks': flips.num_tasks,
                'correct_to_incorrect': flips.correct_to_incorrect,
                'incorrect_to_correct': flips.incorrect_to_correct,
                'flip_rate': flips.rate,
                'mcnemar_p': mcnemar_exact(
                    reference_passed=aligned_baseline.to_numpy(dtype=bool),
                    candidate_passed=aligned_variant.to_numpy(dtype=bool),
                ),
            }
        )
    return pd.DataFrame(rows)


def fidelity_summary(sequences: pd.DataFrame) -> pd.DataFrame:
    """Summarize the KL divergence runs, one row per quantized variant.

    Every token weighs the same: summed values are divided by summed predictions.

    Args:
        sequences: The per-sequence sums of every variant, with the sweep's identity columns.

    Returns:
        pd.DataFrame: The KL divergence per token, the top-1 agreement and both perplexities.
    """
    sums = sequences.groupby(_VARIANT_COLUMNS, dropna=False)[
        ['num_predictions', 'reference_nll', 'candidate_nll', 'kl_divergence', 'top1_agreements']
    ].sum()
    return pd.DataFrame(
        {
            'kl_divergence': sums['kl_divergence'] / sums['num_predictions'],
            'top1_agreement': sums['top1_agreements'] / sums['num_predictions'],
            'reference_perplexity': np.exp(sums['reference_nll'] / sums['num_predictions']),
            'candidate_perplexity': np.exp(sums['candidate_nll'] / sums['num_predictions']),
        }
    ).reset_index()


def rq2_pairs(results: pd.DataFrame, *, memory: pd.DataFrame, pairs: list[tuple[str, str]], score: str) -> pd.DataFrame:
    """Set each larger quantized model against a smaller model at higher precision with a similar footprint.

    Args:
        results: One row per variant with a `score` column, such as a benchmark summary.
        memory: One row per variant with `weight_gib` and `cache_gib`.
        pairs: The variant names of each pair, the larger model first.
        score: The column compared.

    Returns:
        pd.DataFrame: One row per pair, with both scores and both memory totals.
    """
    totals = memory.set_index('variant').eval('total_gib = weight_gib + cache_gib')['total_gib']
    scores = results.set_index('variant')[score]
    return pd.DataFrame(
        [
            {
                'larger': larger,
                'smaller': smaller,
                f'larger_{score}': scores.get(larger, math.nan),
                f'smaller_{score}': scores.get(smaller, math.nan),
                'larger_total_gib': totals.get(larger, math.nan),
                'smaller_total_gib': totals.get(smaller, math.nan),
            }
            for larger, smaller in pairs
        ]
    )


def _differences_to_baseline(
    per_task: pd.DataFrame,
    *,
    task_column: str,
    value_column: str,
    num_resamples: int,
    confidence: float,
    generator: np.random.Generator,
) -> pd.DataFrame:
    """Return each quantized variant's mean difference to its base model's BF16 and its paired bootstrap interval."""
    rows = []
    for (variant, base_model, quantization_method), frame in per_task.groupby(
        ['variant', 'base_model', 'quantization_method'], dropna=False
    ):
        if quantization_method == BASELINE_METHOD:
            continue
        baseline = per_task[
            (per_task['base_model'] == base_model) & (per_task['quantization_method'] == BASELINE_METHOD)
        ]
        variant_values, baseline_values = frame.set_index(task_column)[value_column].align(
            baseline.set_index(task_column)[value_column], join='inner'
        )
        differences = (variant_values - baseline_values).to_numpy(dtype=float)
        low, high = paired_bootstrap_interval(
            differences, num_resamples=num_resamples, confidence=confidence, generator=generator
        )
        rows.append(
            {
                'variant': variant,
                f'{value_column}_difference': differences.mean(),
                f'{value_column}_difference_low': low,
                f'{value_column}_difference_high': high,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            'variant',
            f'{value_column}_difference',
            f'{value_column}_difference_low',
            f'{value_column}_difference_high',
        ],
    )
