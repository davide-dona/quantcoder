import math

import numpy as np
import pandas as pd

from quantcoder.outcomes import OUTCOMES
from quantcoder.statistics import bootstrap_mean_interval, bootstrap_ratio_interval, mcnemar_exact

_VARIANT_COLUMNS = ['model', 'variant', 'method', 'num_bits']


def benchmark_table(
    task_results: pd.DataFrame, *, num_resamples: int, confidence: float, generator: np.random.Generator
) -> pd.DataFrame:
    """Aggregate per-task outcomes into one row per model variant and benchmark.

    pass@1 is the fraction of tasks passed, with every task weighted equally. Each
    variant is also compared with the bf16 variant of its model on the tasks both were
    evaluated on: `delta` is the pass@1 difference, with a paired bootstrap interval,
    and `mcnemar_p` tests whether the two pass the same share of tasks.
    """
    rows = []
    for (benchmark, model), group in task_results.groupby(['benchmark', 'model'], sort=False):
        reference = group[group['variant'] == 'bf16'].set_index('task_id')['passed']
        if reference.empty:
            raise ValueError(f'No bf16 evaluation of {model} on {benchmark} to compare its variants with')
        for variant, tasks in group.groupby('variant', sort=False):
            passed = tasks.set_index('task_id')['passed']
            paired = pd.concat({'reference': reference, 'candidate': passed}, axis=1, join='inner')
            difference = paired['candidate'].to_numpy(float) - paired['reference'].to_numpy(float)
            low, high = bootstrap_mean_interval(
                passed.to_numpy(float), num_resamples=num_resamples, confidence=confidence, generator=generator
            )
            delta_low, delta_high = bootstrap_mean_interval(
                difference, num_resamples=num_resamples, confidence=confidence, generator=generator
            )
            outcome_counts = tasks['outcome'].value_counts()
            rows.append(
                {
                    'benchmark': benchmark,
                    **tasks.iloc[0][_VARIANT_COLUMNS],
                    'weight_gb': tasks['weight_bytes'].iloc[0] / 1e9,
                    'num_tasks': len(tasks),
                    'pass_at_1': passed.mean(),
                    'pass_at_1_low': low,
                    'pass_at_1_high': high,
                    'base_pass_at_1': tasks['base_passed'].mean(),
                    'delta': difference.mean(),
                    'delta_low': delta_low,
                    'delta_high': delta_high,
                    'mcnemar_p': mcnemar_exact(
                        reference_passed=paired['reference'].to_numpy(bool),
                        candidate_passed=paired['candidate'].to_numpy(bool),
                    ),
                    **{outcome: int(outcome_counts.get(outcome, 0)) for outcome in OUTCOMES},
                }
            )
    return pd.DataFrame(rows).sort_values(
        ['benchmark', 'model', 'num_bits', 'method'], ascending=[True, True, False, True]
    )


def fidelity_table(
    sequence_fidelity: pd.DataFrame, *, num_resamples: int, confidence: float, generator: np.random.Generator
) -> pd.DataFrame:
    """Aggregate per-sequence fidelity into one row per quantized model variant.

    Every metric is a mean over next-token predictions, so long sequences weigh more
    than short ones. Intervals resample whole sequences.
    """
    rows = []
    for _, sequences in sequence_fidelity.groupby(_VARIANT_COLUMNS, sort=False):
        num_predictions = sequences['num_predictions'].to_numpy(float)
        intervals = {
            column: bootstrap_ratio_interval(
                sequences[column].to_numpy(float),
                num_predictions,
                num_resamples=num_resamples,
                confidence=confidence,
                generator=generator,
            )
            for column in ('kl_divergence', 'top1_agreements')
        }
        rows.append(
            {
                **sequences.iloc[0][_VARIANT_COLUMNS],
                'num_sequences': len(sequences),
                'reference_perplexity': math.exp(sequences['reference_nll'].sum() / num_predictions.sum()),
                'perplexity': math.exp(sequences['candidate_nll'].sum() / num_predictions.sum()),
                'kl_divergence': sequences['kl_divergence'].sum() / num_predictions.sum(),
                'kl_divergence_low': intervals['kl_divergence'][0],
                'kl_divergence_high': intervals['kl_divergence'][1],
                'top1_agreement': sequences['top1_agreements'].sum() / num_predictions.sum(),
                'top1_agreement_low': intervals['top1_agreements'][0],
                'top1_agreement_high': intervals['top1_agreements'][1],
            }
        )
    return pd.DataFrame(rows).sort_values(['model', 'num_bits', 'method'], ascending=[True, False, True])
