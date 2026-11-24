from dataclasses import dataclass, field
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from omegaconf import MISSING

from quantcoder.analysis.figures import plot_against_bits, plot_against_memory
from quantcoder.analysis.tables import (
    exit_status_shares,
    fidelity_summary,
    flip_summary,
    livecodebench_summary,
    rq2_pairs,
    swe_summary,
)
from quantcoder.config import store_stage_schema


@dataclass
class ReportConfig:
    tables_dir: str = MISSING
    report_dir: str = MISSING
    ks: list[int] = field(default_factory=lambda: [1, 5])
    num_resamples: int = 10000
    confidence: float = 0.95
    seed: int = 0
    # Each pair sets a larger quantized model against a smaller one at higher precision.
    rq2_pairs: list[list[str]] = MISSING


store_stage_schema('report_schema', ReportConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/report')
def main(config: ReportConfig) -> None:
    tables_dir = Path(config.tables_dir)
    report_dir = Path(config.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(config.seed)
    bootstrap = {'num_resamples': config.num_resamples, 'confidence': config.confidence, 'generator': generator}

    def table(name: str) -> pd.DataFrame:
        return pd.read_parquet(tables_dir / f'{name}.parquet')

    memory = table('memory').drop_duplicates('variant')[['variant', 'weight_gib', 'cache_gib']]
    livecodebench = livecodebench_summary(table('livecodebench_sampled'), ks=list(config.ks), **bootstrap)
    requests = table('requests')
    swe = swe_summary(
        table('resolutions'), table('trajectories'), requests[requests['session'] == 'swe_agent'], **bootstrap
    )
    pairs = [(larger, smaller) for larger, smaller in config.rq2_pairs]
    results = {
        'livecodebench': livecodebench,
        'livecodebench_flips': flip_summary(table('livecodebench_greedy'), task_column='question_id'),
        'swe_bench': swe,
        'swe_bench_flips': flip_summary(
            table('resolutions').rename(columns={'resolved': 'passed'}), task_column='instance_id'
        ),
        'swe_bench_exit_status': exit_status_shares(table('trajectories')),
        'fidelity': fidelity_summary(table('fidelity')),
        'memory': memory,
        'rq2_livecodebench': rq2_pairs(livecodebench, memory=memory, pairs=pairs, score='pass@1'),
        'rq2_swe_bench': rq2_pairs(swe, memory=memory, pairs=pairs, score='resolved_rate'),
    }
    for name, frame in results.items():
        frame.to_csv(report_dir / f'{name}.csv', index=False)

    plot_against_bits(
        livecodebench, score='pass@1', label='LiveCodeBench pass@1', path=report_dir / 'rq1_livecodebench.png'
    )
    plot_against_bits(
        swe, score='resolved_rate', label='SWE-bench Verified resolved', path=report_dir / 'rq1_swe_bench.png'
    )
    plot_against_memory(
        livecodebench,
        memory=memory,
        score='pass@1',
        label='LiveCodeBench pass@1',
        path=report_dir / 'rq2_livecodebench.png',
    )
    plot_against_memory(
        swe,
        memory=memory,
        score='resolved_rate',
        label='SWE-bench Verified resolved',
        path=report_dir / 'rq2_swe_bench.png',
    )
    for measure, label in [
        ('mean_steps', 'steps per task'),
        ('mean_malformed_tool_calls', 'malformed tool calls per task'),
        ('mean_repeated_actions', 'repeated actions per task'),
        ('mean_output_tokens', 'output tokens per task'),
        ('mean_model_s', 'model time per task (s)'),
    ]:
        plot_against_bits(swe, score=measure, label=label, path=report_dir / f'rq3_{measure.removeprefix("mean_")}.png')
    print(f'Report in {report_dir}')


if __name__ == '__main__':
    main()
