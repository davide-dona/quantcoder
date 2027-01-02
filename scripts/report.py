import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import outputs
from quantcoder.report import results, statistics, summaries, tables
from quantcoder.report.figures import memory, precision


@dataclasses.dataclass
class ReportConfig:
    bootstrap: statistics.Bootstrap
    equivalence_margin: float
    loop_min_repeated_tool_calls: int
    rq2_pairs: list[summaries.VariantPair]
    rq3_base_model: str


config_store.ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: ReportConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Load the results of every variant, and summarize them, comparing each quantized one with its BF16
    variant_results = results.load_results()
    variant_summaries = summaries.summarize_variants(
        variant_results,
        loop_min_repeated_tool_calls=config.loop_min_repeated_tool_calls,
        bootstrap=config.bootstrap,
    )
    report_dir = outputs.OUTPUT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    # RQ1: what quantization changes, against precision, for each base model
    precision.plot_scores(
        variant_summaries,
        equivalence_margin=config.equivalence_margin,
        path=report_dir / "figure_rq1_scores.pdf",
    )
    precision.plot_fidelity(
        variant_summaries, path=report_dir / "figure_rq1_fidelity.pdf"
    )
    # RQ2: the scores against the memory a variant needs
    memory.plot_scores_against_memory(
        variant_summaries, path=report_dir / "figure_rq2_memory.pdf"
    )
    tables.write_pairs_table(
        summaries.compare_pairs(
            variant_results, pairs=config.rq2_pairs, bootstrap=config.bootstrap
        ),
        path=report_dir / "table_rq2_pairs.tex",
    )
    # RQ3: how the agent's trajectories fail on SWE-bench, for one base model
    tables.write_workflow_table(
        [
            summary
            for summary in variant_summaries
            if summary.variant.base_model.name == config.rq3_base_model
        ],
        path=report_dir / "table_rq3_workflow.tex",
        with_model=False,
    )
    # Appendix
    tables.write_fidelity_table(
        variant_summaries, path=report_dir / "table_appendix_fidelity.tex"
    )
    tables.write_livecodebench_table(
        variant_summaries, path=report_dir / "table_appendix_livecodebench.tex"
    )
    tables.write_livecodebench_errors_table(
        variant_summaries, path=report_dir / "table_appendix_livecodebench_errors.tex"
    )
    tables.write_swe_bench_table(
        variant_summaries, path=report_dir / "table_appendix_swe_bench.tex"
    )
    tables.write_workflow_table(
        variant_summaries, path=report_dir / "table_appendix_workflow.tex"
    )
    tables.write_effort_table(
        variant_summaries, path=report_dir / "table_appendix_swe_bench_effort.tex"
    )
    print(f"Report written to {report_dir}")


if __name__ == "__main__":
    main()
