import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import MISSING

from quantcoder.baseline import differences_to_baseline, flips_against_baseline
from quantcoder.benchmarks.fidelity.sequences import Fidelity, SequenceComparisons
from quantcoder.benchmarks.livecodebench import summary as livecodebench_summary
from quantcoder.benchmarks.livecodebench.generations import Generations
from quantcoder.benchmarks.swe import summary as swe_summary
from quantcoder.benchmarks.swe.resolutions import Resolutions
from quantcoder.benchmarks.swe.trajectories import Trajectories
from quantcoder.config import store_stage_schema
from quantcoder.figures import plot_against_bits, plot_against_memory
from quantcoder.model_variants import ModelVariant
from quantcoder.runs import collect_runs, finished_runs
from quantcoder.serving.memory import MemoryFootprint
from quantcoder.serving.request_log import RequestLog


@dataclass
class ReportConfig:
    output_root: str = 'outputs'
    report_dir: str = MISSING
    # The decoding of each LiveCodeBench run, as named in configs/serving/decoding.
    sampled_decoding: str = 'qwen_nonthinking'
    greedy_decoding: str = 'greedy'
    ks: list[int] = field(default_factory=lambda: [1, 5])
    num_resamples: int = 10000
    confidence: float = 0.95
    # Each bootstrap starts from this seed, so an interval depends only on its own data.
    seed: int = 0
    # Each pair sets a larger quantized model against a smaller one at higher precision.
    rq2_pairs: list[list[str]] = MISSING


store_stage_schema('report_schema', ReportConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/report')
def main(config: ReportConfig) -> None:
    root = Path(config.output_root)
    report_dir = Path(config.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    variant_columns = ModelVariant.IDENTITY_COLUMNS
    generations = collect_runs(
        finished_runs(root / 'livecodebench'),
        read=lambda run: Generations.load(run / Generations.FILE_NAME).frame,
        columns=Generations.COLUMNS,
        identity_columns=variant_columns | {'decoding': 'string'},
    )
    resolutions = collect_runs(
        finished_runs(root / 'evaluate_swe'),
        read=lambda run: Resolutions.load(run / Resolutions.FILE_NAME).frame,
        columns=Resolutions.COLUMNS,
        identity_columns=variant_columns,
    )
    trajectories = collect_runs(
        finished_runs(root / 'swe_agent'),
        read=lambda run: Trajectories.load(run / Trajectories.FILE_NAME).frame,
        columns=Trajectories.COLUMNS,
        identity_columns=variant_columns,
    )
    fidelity = collect_runs(
        finished_runs(root / 'fidelity'),
        read=_read_fidelity,
        columns=Fidelity.COLUMNS,
        identity_columns=variant_columns,
    )
    serve_runs = finished_runs(root / 'serve')
    requests = collect_runs(
        [run for run in serve_runs if (run / RequestLog.FILE_NAME).exists()],
        read=lambda run: RequestLog.from_jsonl(run / RequestLog.FILE_NAME).frame,
        columns=RequestLog.COLUMNS,
        identity_columns=variant_columns | {'session': 'string'},
    )
    # A variant served more than once has one footprint per server, and they agree.
    memory = collect_runs(
        [run for run in serve_runs if (run / MemoryFootprint.FILE_NAME).exists()],
        read=lambda run: pd.DataFrame([asdict(MemoryFootprint.load(run / MemoryFootprint.FILE_NAME))]),
        columns=MemoryFootprint.COLUMNS,
        identity_columns=variant_columns,
    ).drop_duplicates('variant')[['variant', 'weight_gib', 'cache_gib']]

    sampled = generations[generations['decoding'] == config.sampled_decoding]
    greedy = generations[generations['decoding'] == config.greedy_decoding]
    ks = list(config.ks)
    livecodebench = livecodebench_summary.summarize(sampled, ks=ks).merge(
        differences_to_baseline(
            livecodebench_summary.problem_scores(sampled, ks=ks),
            task_column='question_id',
            value_column='pass@1',
            num_resamples=config.num_resamples,
            confidence=config.confidence,
            seed=config.seed,
        ),
        on='variant',
        how='left',
    )
    swe = swe_summary.summarize(resolutions, trajectories, requests[requests['session'] == 'swe_agent']).merge(
        differences_to_baseline(
            resolutions,
            task_column='instance_id',
            value_column='resolved',
            num_resamples=config.num_resamples,
            confidence=config.confidence,
            seed=config.seed,
        ),
        on='variant',
        how='left',
    )
    pairs = [(larger, smaller) for larger, smaller in config.rq2_pairs]
    results = {
        'livecodebench': livecodebench,
        'livecodebench_flips': flips_against_baseline(greedy, task_column='question_id', passed_column='passed'),
        'swe_bench': swe,
        'swe_bench_flips': flips_against_baseline(resolutions, task_column='instance_id', passed_column='resolved'),
        'swe_bench_exit_status': swe_summary.exit_status_shares(trajectories),
        'fidelity': fidelity,
        'memory': memory,
        'rq2_livecodebench': _rq2_pairs(livecodebench, memory=memory, pairs=pairs, score='pass@1'),
        'rq2_swe_bench': _rq2_pairs(swe, memory=memory, pairs=pairs, score='resolved_rate'),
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


def _read_fidelity(run_dir: Path) -> pd.DataFrame:
    """Read a fidelity run's comparisons and average them into one row."""
    return pd.DataFrame([asdict(SequenceComparisons.load(run_dir / SequenceComparisons.FILE_NAME).fidelity())])


def _rq2_pairs(
    results: pd.DataFrame, *, memory: pd.DataFrame, pairs: list[tuple[str, str]], score: str
) -> pd.DataFrame:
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


if __name__ == '__main__':
    main()
