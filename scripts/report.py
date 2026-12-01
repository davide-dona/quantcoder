import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import config_schemas
from quantcoder.report.figures import memory, precision
from quantcoder.report.results import variant_results
from quantcoder.report.tables import fidelity, livecodebench, swe_bench
from quantcoder.runs import pipeline


@dataclasses.dataclass
class ReportConfig:
    output_root: str = omegaconf.MISSING
    sampled_run_kind: str = omegaconf.MISSING
    bootstrap: config_schemas.BootstrapConfig = omegaconf.MISSING


config_store.ConfigStore.instance().store(name="report_schema", node=ReportConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/report")
def main(config: ReportConfig) -> None:
    config_schemas.check_complete(config)
    # Gather the metrics of every variant, and compare each quantized variant with its BF16
    results = variant_results.VariantResults.collect(
        output_root=config.output_root,
        sampled_run_kind=config.sampled_run_kind,
        bootstrap=config.bootstrap,
    )
    directory = pipeline.report_dir(config.output_root)
    directory.mkdir(parents=True, exist_ok=True)
    # Save the numbers behind the tables, then write the tables and figures the paper inputs
    results.save(directory / variant_results.VariantResults.FILE_NAME)
    outputs = {
        # RQ1: what quantization changes, against precision, for each base model
        "figure_rq1_accuracy.pdf": precision.plot_accuracy,
        "figure_rq1_fidelity.pdf": precision.plot_fidelity,
        # RQ2: the scores against the memory a variant needs
        "figure_rq2_memory.pdf": memory.plot_scores_against_memory,
        # RQ3: how the agent works on SWE-bench
        "table_rq3_workflow.tex": swe_bench.WORKFLOW_TABLE.write,
        # Appendix
        "table_appendix_fidelity.tex": fidelity.FIDELITY_TABLE.write,
        "table_appendix_livecodebench.tex": livecodebench.LIVECODEBENCH_TABLE.write,
        "table_appendix_livecodebench_outcomes.tex": livecodebench.LIVECODEBENCH_OUTCOMES_TABLE.write,
        "table_appendix_swe_bench.tex": swe_bench.SWE_BENCH_TABLE.write,
    }
    for file_name, write in outputs.items():
        write(results, path=directory / file_name)
    print(f"Report of {len(results.frame)} variants in {directory}")


if __name__ == "__main__":
    main()
