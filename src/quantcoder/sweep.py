from pathlib import Path

import pandas as pd
import yaml

from quantcoder.runs import read_identity, read_json, read_jsonl


def collect_task_results(*, output_root: Path, sweep: str) -> pd.DataFrame:
    """Return one row per evaluated task of every evaluation run in a sweep.

    Columns: the run identity (model, variant, method, num_bits, benchmark), the size of
    the weights that generated the solutions, and the task's id and outcome.
    """
    rows = []
    for run_dir in sorted((output_root / 'evaluation').glob(f'*/*/*/{sweep}')):
        identity = read_identity(run_dir)
        inference_run = Path(yaml.safe_load((run_dir / 'config.yaml').read_text())['inference_run'])
        weight_bytes = read_json(inference_run / 'summary.json')['weight_bytes']
        for result in read_jsonl(run_dir / 'results.jsonl'):
            rows.append(
                {
                    **identity,
                    'weight_bytes': weight_bytes,
                    'task_id': result['task_id'],
                    'passed': result['outcome'] == 'passed',
                    'base_passed': result['base_status'] == 'pass',
                    'outcome': result['outcome'],
                }
            )
    return pd.DataFrame(rows)


def collect_sequence_fidelity(*, output_root: Path, sweep: str) -> pd.DataFrame:
    """Return one row per held-out sequence of every fidelity run in a sweep."""
    rows = []
    for run_dir in sorted((output_root / 'fidelity').glob(f'*/*/{sweep}')):
        identity = read_identity(run_dir)
        rows.extend({**identity, **sequence} for sequence in read_jsonl(run_dir / 'sequences.jsonl'))
    return pd.DataFrame(rows)
