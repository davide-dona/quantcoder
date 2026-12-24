import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas
from quantcoder.report import metrics as report_metrics
from quantcoder.report.figures import memory, precision
from quantcoder.report.tables import fidelity, livecodebench, pairs, swe_bench
from quantcoder.runs import pipeline


@dataclasses.dataclass
class ReportConfig:
    output_root: str = omegaconf.MISSING
    sampled_run_kind: str = omegaconf.MISSING
    greedy_run_kind: str = omegaconf.MISSING
    bootstrap: config_schemas.BootstrapConfig = omegaconf.MISSING
    equivalence_margin: float = omegaconf.MISSING
    loop_min_repeated_tool_calls: int = omegaconf.MISSING
    rq2_pairs: list[config_schemas.VariantPairConfig] = omegaconf.MISSING
    rq3_base_model: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(config: ReportConfig) -> None:
    config_schemas.check_complete(config)
    # Gather each source's metrics once, comparing each quantized variant with its BF16
    memory_metrics = report_metrics.memory(output_root=config.output_root)
    fidelity_metrics = report_metrics.fidelity(output_root=config.output_root)
    livecodebench_metrics = report_metrics.livecodebench(
        output_root=config.output_root,
        sampled_run_kind=config.sampled_run_kind,
        greedy_run_kind=config.greedy_run_kind,
        bootstrap=config.bootstrap,
    )
    swe_bench_metrics = report_metrics.swe_bench(
        output_root=config.output_root,
        loop_min_repeated_tool_calls=config.loop_min_repeated_tool_calls,
        bootstrap=config.bootstrap,
    )
    directory = pipeline.report_dir(config.output_root)
    directory.mkdir(parents=True, exist_ok=True)
    # RQ1: what quantization changes, against precision, for each base model
    precision.plot_scores(
        livecodebench=livecodebench_metrics,
        swe_bench=swe_bench_metrics,
        equivalence_margin=config.equivalence_margin,
        path=directory / "figure_rq1_scores.pdf",
    )
    precision.plot_fidelity(
        fidelity_metrics, path=directory / "figure_rq1_fidelity.pdf"
    )
    # RQ2: the scores against the memory a variant needs
    memory.plot_scores_against_memory(
        memory=memory_metrics,
        livecodebench=livecodebench_metrics,
        swe_bench=swe_bench_metrics,
        path=directory / "figure_rq2_memory.pdf",
    )
    pairs.write_pairs_table(
        report_metrics.pair_comparisons(
            output_root=config.output_root,
            sampled_run_kind=config.sampled_run_kind,
            pairs=config.rq2_pairs,
            bootstrap=config.bootstrap,
        ),
        path=directory / "table_rq2_pairs.tex",
    )
    # RQ3: how the agent's runs fail on SWE-bench, for one base model
    swe_bench.SWE_BENCH_WORKFLOW_TABLE.write(
        swe_bench_metrics[swe_bench_metrics["base_model"] == config.rq3_base_model],
        path=directory / "table_rq3_workflow.tex",
        with_model=False,
    )
    # Appendix
    fidelity.FIDELITY_TABLE.write(
        fidelity_metrics, path=directory / "table_appendix_fidelity.tex"
    )
    livecodebench.LIVECODEBENCH_TABLE.write(
        livecodebench_metrics, path=directory / "table_appendix_livecodebench.tex"
    )
    livecodebench.LIVECODEBENCH_ERRORS_TABLE.write(
        livecodebench_metrics,
        path=directory / "table_appendix_livecodebench_errors.tex",
    )
    swe_bench.SWE_BENCH_TABLE.write(
        swe_bench_metrics, path=directory / "table_appendix_swe_bench.tex"
    )
    swe_bench.SWE_BENCH_WORKFLOW_TABLE.write(
        swe_bench_metrics, path=directory / "table_appendix_workflow.tex"
    )
    swe_bench.SWE_BENCH_EFFORT_TABLE.write(
        swe_bench_metrics, path=directory / "table_appendix_swe_bench_effort.tex"
    )
    print(f"Report written to {directory}")


if __name__ == "__main__":
    main()
