from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING

from quantcoder.benchmarks.fidelity import summary as fidelity_summary
from quantcoder.benchmarks.fidelity.sequence_comparisons import SequenceComparisons
from quantcoder.benchmarks.livecodebench import summary as livecodebench_summary
from quantcoder.benchmarks.livecodebench.answers import Answers
from quantcoder.benchmarks.swe import summary as swe_summary
from quantcoder.benchmarks.swe.grading.resolutions import Resolutions
from quantcoder.benchmarks.swe.solving.trajectory_stats import TrajectoryStats
from quantcoder.config import BootstrapConfig, check_complete
from quantcoder.results.baseline import differences_to_baseline, flips_against_baseline
from quantcoder.results.variant_results import VariantResults, variant_results
from quantcoder.runs.pipeline import (
    FIDELITY,
    LIVECODEBENCH,
    SERVE,
    SWE_GRADE,
    SWE_SOLVE,
    results_dir,
)
from quantcoder.serving.memory_footprint import MemoryFootprint
from quantcoder.serving.request_log import RequestLog


@dataclass
class ResultsConfig:
    output_root: str = MISSING
    sampled_run_kind: str = MISSING
    greedy_run_kind: str = MISSING
    bootstrap: BootstrapConfig = MISSING


ConfigStore.instance().store(name="results_schema", node=ResultsConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/results")
def main(config: ResultsConfig) -> None:
    check_complete(config)
    output_root = config.output_root
    # Collect the LiveCodeBench answers, split into the sampled and the greedy runs
    answers = LIVECODEBENCH.collect(output_root=output_root, table=Answers)
    sampled = answers[answers["run_kind"] == config.sampled_run_kind]
    greedy = answers[answers["run_kind"] == config.greedy_run_kind]
    # Collect the SWE-bench resolutions, which both the summary and the comparisons to BF16 read
    resolutions = SWE_GRADE.collect(output_root=output_root, table=Resolutions)
    significance_level = 1 - config.bootstrap.confidence

    # Summarize each benchmark per variant, compare each quantized variant with its BF16, and gather one row per variant
    results = variant_results(
        [
            # A variant served more than once has one footprint per server, and they agree.
            SERVE.collect(
                output_root=output_root, table=MemoryFootprint
            ).drop_duplicates("variant"),
            # Fidelity to BF16 on the held-out code text
            fidelity_summary.summarize(
                FIDELITY.collect(output_root=output_root, table=SequenceComparisons)
            ),
            # LiveCodeBench: pass@k from the sampled runs, flips from the greedy ones
            livecodebench_summary.summarize(sampled),
            differences_to_baseline(
                livecodebench_summary.problem_scores(sampled),
                task_column="question_id",
                value_column="pass@1",
                prefix="lcb",
                bootstrap=config.bootstrap,
            ),
            flips_against_baseline(
                greedy,
                task_column="question_id",
                passed_column="passed",
                prefix="lcb",
                significance_level=significance_level,
            ),
            # SWE-bench: the resolved rate and the workflow, with tokens and model time from the request logs
            swe_summary.summarize(
                resolutions=resolutions,
                trajectory_stats=SWE_SOLVE.collect(
                    output_root=output_root, table=TrajectoryStats
                ),
                requests=SERVE.collect(output_root=output_root, table=RequestLog),
            ),
            differences_to_baseline(
                resolutions,
                task_column="instance_id",
                value_column="resolved",
                prefix="swe",
                bootstrap=config.bootstrap,
            ),
            flips_against_baseline(
                resolutions,
                task_column="instance_id",
                passed_column="resolved",
                prefix="swe",
                significance_level=significance_level,
            ),
        ]
    )
    # Save the results, which the report stage reads
    path = results_dir(output_root) / VariantResults.FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    results.save(path)
    print(f"Results of {len(results.frame)} variants in {path}")


if __name__ == "__main__":
    main()
