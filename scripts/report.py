from dataclasses import asdict, dataclass
from pathlib import Path

import hydra
import pandas as pd
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.benchmarks.fidelity import summary as fidelity_summary
from quantcoder.benchmarks.fidelity.sequence_comparisons import SequenceComparisons
from quantcoder.benchmarks.livecodebench import summary as livecodebench_summary
from quantcoder.benchmarks.livecodebench.generations import Generations
from quantcoder.benchmarks.swe import summary as swe_summary
from quantcoder.benchmarks.swe.resolutions import Resolutions
from quantcoder.benchmarks.swe.trajectories import Trajectories
from quantcoder.model_variants import ModelVariant
from quantcoder.report.baseline import differences_to_baseline, flips_against_baseline
from quantcoder.report.figures import plot_scores_against_memory
from quantcoder.report.latex import (
    fidelity_table,
    livecodebench_table,
    swe_bench_table,
    workflow_table,
)
from quantcoder.report.results import variant_results
from quantcoder.runs import collect_runs, finished_runs
from quantcoder.serving.memory_footprint import MemoryFootprint
from quantcoder.serving.request_log import RequestLog

# The pass@k columns of the LiveCodeBench table.
_PASS_AT_KS = [1, 5]
# The decoding of each LiveCodeBench run, as named in configs/serving/decoding.
_SAMPLED_DECODING = "qwen_nonthinking"
_GREEDY_DECODING = "greedy"
_NUM_RESAMPLES = 10000
_CONFIDENCE = 0.95
# Each bootstrap starts from this seed, so an interval depends only on its own data.
_SEED = 0


@dataclass
class ReportConfig:
    output_root: str = "outputs"
    report_dir: str = MISSING


ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(config: ReportConfig) -> None:
    root = Path(config.output_root)
    report_dir = Path(config.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    variant_columns = ModelVariant.IDENTITY_COLUMNS
    generations = collect_runs(
        finished_runs(root / "livecodebench"),
        read=lambda run: Generations.load(run / Generations.FILE_NAME).frame,
        columns=Generations.COLUMNS,
        identity_columns=variant_columns | {"decoding": "string"},
    )
    resolutions = collect_runs(
        finished_runs(root / "swe_harness"),
        read=lambda run: Resolutions.load(run / Resolutions.FILE_NAME).frame,
        columns=Resolutions.COLUMNS,
        identity_columns=variant_columns,
    )
    trajectories = collect_runs(
        finished_runs(root / "swe_agent"),
        read=lambda run: Trajectories.load(run / Trajectories.FILE_NAME).frame,
        columns=Trajectories.COLUMNS,
        identity_columns=variant_columns,
    )
    comparisons = collect_runs(
        finished_runs(root / "fidelity"),
        read=lambda run: (
            SequenceComparisons.load(run / SequenceComparisons.FILE_NAME).frame
        ),
        columns=SequenceComparisons.COLUMNS,
        identity_columns=variant_columns,
    )
    serve_runs = finished_runs(root / "serve")
    requests = collect_runs(
        [run for run in serve_runs if (run / RequestLog.FILE_NAME).exists()],
        read=lambda run: RequestLog.load(run / RequestLog.FILE_NAME).frame,
        columns=RequestLog.COLUMNS,
        identity_columns=variant_columns | {"session": "string"},
    )
    # A variant served more than once has one footprint per server, and they agree.
    memory = collect_runs(
        [run for run in serve_runs if (run / MemoryFootprint.FILE_NAME).exists()],
        read=lambda run: pd.DataFrame(
            [asdict(MemoryFootprint.load(run / MemoryFootprint.FILE_NAME))]
        ),
        columns=MemoryFootprint.COLUMNS,
        identity_columns=variant_columns,
    ).drop_duplicates("variant")

    sampled = generations[generations["decoding"] == _SAMPLED_DECODING]
    greedy = generations[generations["decoding"] == _GREEDY_DECODING]
    bootstrap = {
        "num_resamples": _NUM_RESAMPLES,
        "confidence": _CONFIDENCE,
        "seed": _SEED,
    }
    livecodebench = livecodebench_summary.summarize(sampled, ks=_PASS_AT_KS).merge(
        differences_to_baseline(
            livecodebench_summary.problem_scores(sampled, ks=_PASS_AT_KS),
            task_column="question_id",
            value_column="pass@1",
            **bootstrap,
        ),
        on="variant",
        how="left",
    )
    swe_bench = swe_summary.summarize(
        resolutions=resolutions,
        trajectories=trajectories,
        requests=requests[requests["session"] == "swe_agent"],
    ).merge(
        differences_to_baseline(
            resolutions, task_column="instance_id", value_column="resolved", **bootstrap
        ),
        on="variant",
        how="left",
    )
    results = variant_results(
        memory=memory,
        fidelity=fidelity_summary.summarize(comparisons),
        livecodebench=livecodebench,
        livecodebench_flips=flips_against_baseline(
            greedy, task_column="question_id", passed_column="passed"
        ),
        swe_bench=swe_bench,
        swe_bench_flips=flips_against_baseline(
            resolutions, task_column="instance_id", passed_column="resolved"
        ),
    )
    write_report(results, significance_level=1 - _CONFIDENCE, report_dir=report_dir)
    print(f"Report in {report_dir}")


def write_report(
    results: pd.DataFrame,
    *,
    significance_level: float,
    report_dir: Path,
) -> None:
    """Write the four tables and the figure the paper inputs.

    Args:
        results: One row per variant, with the columns of `VARIANT_RESULTS_COLUMNS`.
        significance_level: The McNemar p-value under which flips are marked significant.
        report_dir: The directory written to.
    """
    tables = {
        "table_fidelity.tex": fidelity_table(results),
        "table_livecodebench.tex": livecodebench_table(
            results, significance_level=significance_level
        ),
        "table_swe_bench.tex": swe_bench_table(
            results, significance_level=significance_level
        ),
        "table_workflow.tex": workflow_table(results),
    }
    for file_name, table in tables.items():
        (report_dir / file_name).write_text(table)
    plot_scores_against_memory(results, path=report_dir / "figure_memory.pdf")


if __name__ == "__main__":
    main()
