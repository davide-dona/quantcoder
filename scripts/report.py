from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.config import check_complete
from quantcoder.report.figures import plot_scores_against_memory
from quantcoder.report.latex import (
    fidelity_table,
    livecodebench_table,
    swe_bench_table,
    workflow_table,
)
from quantcoder.results.variant_results import VariantResults
from quantcoder.runs.pipeline import report_dir, results_dir


@dataclass
class ReportConfig:
    output_root: str = MISSING


ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(config: ReportConfig) -> None:
    check_complete(config)
    # Load the results of every variant, saved by the results stage
    results = VariantResults.load(
        results_dir(config.output_root) / VariantResults.FILE_NAME
    ).frame
    directory = report_dir(config.output_root)
    directory.mkdir(parents=True, exist_ok=True)
    # Write the four tables and the figure the paper inputs
    tables = {
        "table_fidelity.tex": fidelity_table(results),
        "table_livecodebench.tex": livecodebench_table(results),
        "table_swe_bench.tex": swe_bench_table(results),
        "table_workflow.tex": workflow_table(results),
    }
    for file_name, table in tables.items():
        (directory / file_name).write_text(table)
    plot_scores_against_memory(results, path=directory / "figure_memory.pdf")
    print(f"Report in {directory}")


if __name__ == "__main__":
    main()
