from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.config import BootstrapConfig, check_complete
from quantcoder.report.appendix_figures import (
    plot_answer_outcomes,
    plot_fidelity_against_accuracy,
    plot_swe_time,
)
from quantcoder.report.latex import (
    fidelity_table,
    livecodebench_table,
    swe_bench_table,
    workflow_table,
)
from quantcoder.report.memory_figure import plot_scores_against_memory
from quantcoder.report.precision_figures import (
    plot_accuracy_differences,
    plot_fidelity,
    plot_flips,
    plot_scores,
)
from quantcoder.report.results import VariantResults
from quantcoder.runs.pipeline import report_dir


@dataclass
class ReportConfig:
    output_root: str = MISSING
    sampled_run_kind: str = MISSING
    greedy_run_kind: str = MISSING
    bootstrap: BootstrapConfig = MISSING


ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(config: ReportConfig) -> None:
    check_complete(config)
    # Gather the metrics of every variant, and compare each quantized variant with its BF16
    results = VariantResults.collect(
        output_root=config.output_root,
        sampled_run_kind=config.sampled_run_kind,
        greedy_run_kind=config.greedy_run_kind,
        bootstrap=config.bootstrap,
    )
    directory = report_dir(config.output_root)
    directory.mkdir(parents=True, exist_ok=True)
    # Save the numbers behind the tables, then write the tables and figures the paper inputs
    results.save(directory / VariantResults.FILE_NAME)
    frame = results.frame
    tables = {
        "table_fidelity.tex": fidelity_table(frame),
        "table_livecodebench.tex": livecodebench_table(frame),
        "table_swe_bench.tex": swe_bench_table(frame),
        "table_workflow.tex": workflow_table(frame),
    }
    for file_name, table in tables.items():
        (directory / file_name).write_text(table)
    figures = {
        # RQ1: what quantization changes, against precision, for each base model
        "figure_rq1_fidelity.pdf": plot_fidelity,
        "figure_rq1_accuracy.pdf": plot_accuracy_differences,
        "figure_rq1_flips.pdf": plot_flips,
        # RQ2: the scores against the memory a variant needs
        "figure_rq2_memory.pdf": plot_scores_against_memory,
        # Appendix
        "figure_appendix_scores.pdf": plot_scores,
        "figure_appendix_answer_outcomes.pdf": plot_answer_outcomes,
        "figure_appendix_swe_time.pdf": plot_swe_time,
        "figure_appendix_fidelity_accuracy.pdf": plot_fidelity_against_accuracy,
    }
    for file_name, plot in figures.items():
        plot(frame, path=directory / file_name)
    print(f"Report of {len(frame)} variants in {directory}")


if __name__ == "__main__":
    main()
