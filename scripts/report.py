from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.config import BootstrapConfig, check_complete
from quantcoder.report.figures.memory import plot_scores_against_memory
from quantcoder.report.figures.precision import plot_accuracy, plot_fidelity
from quantcoder.report.results.variant_results import VariantResults
from quantcoder.report.tables.fidelity import FIDELITY_TABLE
from quantcoder.report.tables.livecodebench import (
    LIVECODEBENCH_OUTCOMES_TABLE,
    LIVECODEBENCH_TABLE,
)
from quantcoder.report.tables.swe_bench import SWE_BENCH_TABLE, WORKFLOW_TABLE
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
    outputs = {
        # RQ1: what quantization changes, against precision, for each base model
        "figure_rq1_accuracy.pdf": plot_accuracy,
        "figure_rq1_fidelity.pdf": plot_fidelity,
        # RQ2: the scores against the memory a variant needs
        "figure_rq2_memory.pdf": plot_scores_against_memory,
        # RQ3: how the agent works on SWE-bench
        "table_rq3_workflow.tex": WORKFLOW_TABLE.write,
        # Appendix
        "table_appendix_fidelity.tex": FIDELITY_TABLE.write,
        "table_appendix_livecodebench.tex": LIVECODEBENCH_TABLE.write,
        "table_appendix_livecodebench_outcomes.tex": LIVECODEBENCH_OUTCOMES_TABLE.write,
        "table_appendix_swe_bench.tex": SWE_BENCH_TABLE.write,
    }
    for file_name, write in outputs.items():
        write(results, path=directory / file_name)
    print(f"Report of {len(results.frame)} variants in {directory}")


if __name__ == "__main__":
    main()
