from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.config import BootstrapConfig, check_complete
from quantcoder.report.latex import (
    fidelity_table,
    livecodebench_outcomes_table,
    livecodebench_table,
    swe_bench_table,
    workflow_table,
)
from quantcoder.report.memory_figure import plot_scores_against_memory
from quantcoder.report.precision_figures import plot_accuracy, plot_fidelity
from quantcoder.report.results import VariantResults
from quantcoder.runs.pipeline import report_dir


@dataclass
class ReportConfig:
    output_root: str = MISSING
    sampled_run_kind: str = MISSING
    bootstrap: BootstrapConfig = MISSING


ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(config: ReportConfig) -> None:
    check_complete(config)
    # Gather the metrics of every variant, and compare each quantized variant with its BF16
    results = VariantResults.collect(
        output_root=config.output_root,
        sampled_run_kind=config.sampled_run_kind,
        bootstrap=config.bootstrap,
    )
    directory = report_dir(config.output_root)
    directory.mkdir(parents=True, exist_ok=True)
    # Save the numbers behind the tables, then write the tables and figures the paper inputs
    results.save(directory / VariantResults.FILE_NAME)
    frame = results.frame
    tables = {
        # RQ3: how the agent works on SWE-bench
        "table_rq3_workflow.tex": workflow_table(frame),
        # Appendix
        "table_appendix_fidelity.tex": fidelity_table(frame),
        "table_appendix_livecodebench.tex": livecodebench_table(frame),
        "table_appendix_livecodebench_outcomes.tex": livecodebench_outcomes_table(
            frame
        ),
        "table_appendix_swe_bench.tex": swe_bench_table(frame),
    }
    for file_name, table in tables.items():
        (directory / file_name).write_text(table)
    figures = {
        # RQ1: what quantization changes, against precision, for each base model
        "figure_rq1_accuracy.pdf": plot_accuracy,
        "figure_rq1_fidelity.pdf": plot_fidelity,
        # RQ2: the scores against the memory a variant needs
        "figure_rq2_memory.pdf": plot_scores_against_memory,
    }
    for file_name, plot in figures.items():
        plot(frame, path=directory / file_name)
    print(f"Report of {len(frame)} variants in {directory}")


if __name__ == "__main__":
    main()
