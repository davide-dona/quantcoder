import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import runs
from quantcoder.benchmarks import summaries
from quantcoder.benchmarks.fidelity import metrics as fidelity_metrics
from quantcoder.benchmarks.livecodebench import problem_results
from quantcoder.benchmarks.livecodebench import summary as livecodebench_summary
from quantcoder.benchmarks.swe_bench import summary as swe_bench_summary
from quantcoder.benchmarks.swe_bench import task_results
from quantcoder.report import comparisons
from quantcoder.report.figures import memory, precision
from quantcoder.report.tables import fidelity, layout, livecodebench, pairs, swe_bench
from quantcoder.serving import memory_metrics


@dataclasses.dataclass
class ReportConfig:
    bootstrap: summaries.Bootstrap
    equivalence_margin: float
    loop_min_repeated_tool_calls: int
    rq2_pairs: list[summaries.VariantPair]
    rq3_base_model: str


config_store.ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: ReportConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Read the results of every variant. One served more than once has one row per server, and they agree
    memory_frame = runs.collect(
        stage=runs.Stage.SERVE, table=memory_metrics.MemoryMetrics
    ).drop_duplicates("variant")
    fidelity_frame = comparisons.with_baseline_perplexity(
        runs.collect(
            stage=runs.Stage.FIDELITY_COMPARE, table=fidelity_metrics.FidelityMetrics
        )
    )
    problems = runs.collect(
        stage=runs.Stage.LIVECODEBENCH_GRADE, table=problem_results.ProblemResults
    )
    tasks = runs.collect(
        stage=runs.Stage.SWE_BENCH_GRADE, table=task_results.TaskResults
    )
    # Summarize each benchmark, comparing each quantized variant with its BF16
    livecodebench_frame = livecodebench_summary.summarize_problems(
        problems, bootstrap=config.bootstrap
    )
    swe_bench_frame = swe_bench_summary.summarize_tasks(
        tasks,
        loop_min_repeated_tool_calls=config.loop_min_repeated_tool_calls,
        bootstrap=config.bootstrap,
    )
    report_dir = runs.OUTPUT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    # RQ1: what quantization changes, against precision, for each base model
    precision.plot_scores(
        livecodebench=livecodebench_frame,
        swe_bench=swe_bench_frame,
        equivalence_margin=config.equivalence_margin,
        path=report_dir / "figure_rq1_scores.pdf",
    )
    precision.plot_fidelity(fidelity_frame, path=report_dir / "figure_rq1_fidelity.pdf")
    # RQ2: the scores against the memory a variant needs
    memory.plot_scores_against_memory(
        memory=memory_frame,
        livecodebench=livecodebench_frame,
        swe_bench=swe_bench_frame,
        path=report_dir / "figure_rq2_memory.pdf",
    )
    pairs.write_pairs_table(
        comparisons.pair_comparisons(
            problems=problems,
            tasks=tasks,
            memory=memory_frame,
            pairs=config.rq2_pairs,
            bootstrap=config.bootstrap,
        ),
        path=report_dir / "table_rq2_pairs.tex",
    )
    # RQ3: how the agent's trajectories fail on SWE-bench, for one base model
    layout.write_variants_table(
        swe_bench_frame[swe_bench_frame["base_model"] == config.rq3_base_model],
        columns=swe_bench.SWE_BENCH_WORKFLOW_COLUMNS,
        path=report_dir / "table_rq3_workflow.tex",
        with_model=False,
    )
    # Appendix
    layout.write_variants_table(
        fidelity_frame,
        columns=fidelity.FIDELITY_COLUMNS,
        path=report_dir / "table_appendix_fidelity.tex",
    )
    layout.write_variants_table(
        livecodebench_frame,
        columns=livecodebench.LIVECODEBENCH_COLUMNS,
        path=report_dir / "table_appendix_livecodebench.tex",
    )
    layout.write_variants_table(
        livecodebench_frame,
        columns=livecodebench.LIVECODEBENCH_ERRORS_COLUMNS,
        path=report_dir / "table_appendix_livecodebench_errors.tex",
    )
    layout.write_variants_table(
        swe_bench_frame,
        columns=swe_bench.SWE_BENCH_COLUMNS,
        path=report_dir / "table_appendix_swe_bench.tex",
    )
    layout.write_variants_table(
        swe_bench_frame,
        columns=swe_bench.SWE_BENCH_WORKFLOW_COLUMNS,
        path=report_dir / "table_appendix_workflow.tex",
    )
    layout.write_variants_table(
        swe_bench_frame,
        columns=swe_bench.SWE_BENCH_EFFORT_COLUMNS,
        path=report_dir / "table_appendix_swe_bench_effort.tex",
    )
    print(f"Report written to {report_dir}")


if __name__ == "__main__":
    main()
