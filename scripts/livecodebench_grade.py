import dataclasses

import hydra
import omegaconf
from hydra.core import config_store

from quantcoder import outputs, variants
from quantcoder.benchmarks.livecodebench import generation, grading, problem_results
from quantcoder.benchmarks.livecodebench import problems as livecodebench_problems


@dataclasses.dataclass
class LiveCodeBenchGradeConfig(variants.VariantConfig):
    livecodebench_problems: livecodebench_problems.ProblemSet
    livecodebench_generation: generation.GenerationSetup
    num_workers: int
    test_timeout_s: int


config_store.ConfigStore.instance().store(
    name="livecodebench_grade_schema", node=LiveCodeBenchGradeConfig
)


@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="stages/livecodebench_grade",
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: LiveCodeBenchGradeConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant = config.variant
    # Skip the generations if they are already graded
    writer = outputs.OutputWriter(
        stage=outputs.Stage.LIVECODEBENCH_GRADE,
        config=config,
        output_name=config.livecodebench_generation.name,
    )
    if writer.is_already_saved():
        print(
            f"Already saved, skipping: {writer.dir} (move it away to run the stage again)"
        )
        return

    # Find the generate output whose generations are graded
    generate_output = outputs.SavedOutput(
        stage=outputs.Stage.LIVECODEBENCH_GENERATE,
        variant=variant,
        output_name=config.livecodebench_generation.name,
    )
    generations = generation.Generations.load(generate_output.dir)
    problems = config.livecodebench_problems.load()

    with writer.draft() as draft_dir:
        print(
            f"Grading the generations of {variant.name} ({config.livecodebench_generation.name})"
        )
        # Run LiveCodeBench's tests on every generation, and save the grade of each
        grades = grading.grade_generations(
            problems=problems,
            generations=generations,
            num_workers=config.num_workers,
            test_timeout_s=config.test_timeout_s,
        )
        grades.save(draft_dir)
        # Measure every problem from its generations and their grades
        problem_results.ProblemResults.of(generations=generations, grades=grades).save(
            draft_dir
        )


if __name__ == "__main__":
    main()
