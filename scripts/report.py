from dataclasses import asdict, dataclass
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
from quantcoder.model_variants import ModelVariant
from quantcoder.report.figures import plot_scores_against_memory
from quantcoder.report.names import Names
from quantcoder.report.results import variant_results
from quantcoder.report.tables import fidelity_table, livecodebench_table, swe_bench_table, workflow_table
from quantcoder.runs import collect_runs, finished_runs
from quantcoder.serving.memory import MemoryFootprint
from quantcoder.serving.request_log import RequestLog

# The pass@k columns of the LiveCodeBench table.
_PASS_AT_KS = [1, 5]


@dataclass
class ReportConfig:
    output_root: str = 'outputs'
    report_dir: str = MISSING
    # The paper's macro definitions, which LaTeX reads to measure the figure's text.
    paper_macros: str = MISSING
    # The decoding of each LiveCodeBench run, as named in configs/serving/decoding.
    sampled_decoding: str = 'qwen_nonthinking'
    greedy_decoding: str = 'greedy'
    num_resamples: int = 10000
    confidence: float = 0.95
    # Each bootstrap starts from this seed, so an interval depends only on its own data.
    seed: int = 0
    # The macro name of each base model and quantization method; their order is the order of the rows.
    model_macros: dict[str, str] = MISSING
    method_macros: dict[str, str] = MISSING
    # Groups of variants with similar memory compared for RQ2, each marked with one letter in the tables.
    rq2_groups: list[list[str]] = MISSING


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
    ).drop_duplicates('variant')

    sampled = generations[generations['decoding'] == config.sampled_decoding]
    greedy = generations[generations['decoding'] == config.greedy_decoding]
    bootstrap = {'num_resamples': config.num_resamples, 'confidence': config.confidence, 'seed': config.seed}
    livecodebench = livecodebench_summary.summarize(sampled, ks=_PASS_AT_KS).merge(
        differences_to_baseline(
            livecodebench_summary.problem_scores(sampled, ks=_PASS_AT_KS),
            task_column='question_id',
            value_column='pass@1',
            **bootstrap,
        ),
        on='variant',
        how='left',
    )
    swe_bench = swe_summary.summarize(resolutions, trajectories, requests[requests['session'] == 'swe_agent']).merge(
        differences_to_baseline(resolutions, task_column='instance_id', value_column='resolved', **bootstrap),
        on='variant',
        how='left',
    )
    results = variant_results(
        memory=memory,
        fidelity=fidelity,
        livecodebench=livecodebench,
        livecodebench_flips=flips_against_baseline(greedy, task_column='question_id', passed_column='passed'),
        swe_bench=swe_bench,
        swe_bench_flips=flips_against_baseline(resolutions, task_column='instance_id', passed_column='resolved'),
    )
    write_report(
        results,
        names=Names(model_macros=dict(config.model_macros), method_macros=dict(config.method_macros)),
        rq2_groups=[list(group) for group in config.rq2_groups],
        significance_level=1 - config.confidence,
        paper_macros=Path(config.paper_macros),
        report_dir=report_dir,
    )
    print(f'Report in {report_dir}')


def write_report(
    results: pd.DataFrame,
    *,
    names: Names,
    rq2_groups: list[list[str]],
    significance_level: float,
    paper_macros: Path,
    report_dir: Path,
) -> None:
    """Write the four tables and the figure the paper inputs.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        names: The macros that display each base model and method, and their order.
        rq2_groups: The variant names of each group of similar memory compared for RQ2.
        significance_level: The McNemar p-value under which flips are marked significant.
        paper_macros: The paper's macro definitions, read by LaTeX to measure the figure's text.
        report_dir: The directory written to.
    """
    tables = {
        'table_fidelity.tex': fidelity_table(results, names=names, rq2_groups=rq2_groups),
        'table_livecodebench.tex': livecodebench_table(results, names=names, significance_level=significance_level),
        'table_swe_bench.tex': swe_bench_table(results, names=names, significance_level=significance_level),
        'table_workflow.tex': workflow_table(results, names=names),
    }
    for file_name, table in tables.items():
        (report_dir / file_name).write_text(table)
    plot_scores_against_memory(results, names=names, macros_path=paper_macros, path=report_dir / 'figure_memory.pgf')


def _read_fidelity(run_dir: Path) -> pd.DataFrame:
    """Read a fidelity run's comparisons and average them into one row."""
    return pd.DataFrame([asdict(SequenceComparisons.load(run_dir / SequenceComparisons.FILE_NAME).fidelity())])


if __name__ == '__main__':
    main()
