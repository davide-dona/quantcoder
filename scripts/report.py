import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import outputs
from quantcoder.report import results, statistics
from quantcoder.report.figures import memory, precision
from quantcoder.report.tables import (
    accuracy_differences,
    livecodebench,
    memory_fidelity,
    pairs,
    swe_bench,
)


@dataclasses.dataclass
class ReportConfig:
    bootstrap: statistics.Bootstrap
    equivalence_margin: float
    loop_min_repeated_tool_calls: int
    rq2_pairs: list[pairs.VariantPair]
    rq3_base_model: str


config_store.ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(composed_config: omegaconf.DictConfig) -> None:
    config: ReportConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant_results = results.load_results()
    report_dir = outputs.OUTPUT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    # RQ1: what quantization changes, against precision, for each base model
    precision.plot_accuracy_differences(
        variant_results,
        bootstrap=config.bootstrap,
        equivalence_margin=config.equivalence_margin,
        path=report_dir / "figure_rq1_scores.pdf",
    )
    precision.plot_fidelity(
        variant_results, path=report_dir / "figure_rq1_fidelity.pdf"
    )
    # RQ2: the accuracy against the memory a variant needs
    memory.plot_accuracy_against_memory(
        variant_results,
        bootstrap=config.bootstrap,
        path=report_dir / "figure_rq2_memory.pdf",
    )
    pairs.write_pairs_table(
        variant_results,
        pairs=config.rq2_pairs,
        bootstrap=config.bootstrap,
        path=report_dir / "table_rq2_pairs.tex",
    )
    # RQ3: how the agent's trajectories fail on SWE-bench, for one base model
    swe_bench.write_base_model_workflow_table(
        [
            result
            for result in variant_results
            if result.variant.base_model.name == config.rq3_base_model
        ],
        loop_min_repeated_tool_calls=config.loop_min_repeated_tool_calls,
        path=report_dir / "table_rq3_workflow.tex",
    )
    # Appendix: the full results of every variant
    memory_fidelity.write_memory_fidelity_table(
        variant_results, path=report_dir / "table_appendix_memory_fidelity.tex"
    )
    accuracy_differences.write_accuracy_differences_table(
        variant_results,
        bootstrap=config.bootstrap,
        path=report_dir / "table_appendix_accuracy_differences.tex",
    )
    livecodebench.write_scores_table(
        variant_results,
        bootstrap=config.bootstrap,
        path=report_dir / "table_appendix_livecodebench_scores.tex",
    )
    livecodebench.write_outcomes_table(
        variant_results, path=report_dir / "table_appendix_livecodebench_outcomes.tex"
    )
    swe_bench.write_scores_table(
        variant_results,
        bootstrap=config.bootstrap,
        path=report_dir / "table_appendix_swe_bench_scores.tex",
    )
    swe_bench.write_workflow_table(
        variant_results,
        loop_min_repeated_tool_calls=config.loop_min_repeated_tool_calls,
        path=report_dir / "table_appendix_swe_bench_workflow.tex",
    )
    swe_bench.write_effort_table(
        variant_results, path=report_dir / "table_appendix_swe_bench_effort.tex"
    )
    print(f"Report written to {report_dir}")


if __name__ == "__main__":
    main()
