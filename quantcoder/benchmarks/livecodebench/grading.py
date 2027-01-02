import json

from lcb_runner.benchmarks import code_generation as code_generation_benchmark
from lcb_runner.evaluation import compute_code_generation_metrics

from quantcoder import tables
from quantcoder.benchmarks.livecodebench import generation, outcomes


class GenerationGrades(tables.Table):
    """The grade of every generation of one variant and setup, one row per problem and generation."""

    FILE_NAME = "generation_grades.jsonl"
    COLUMNS = {
        "question_id": "string",
        "generation_index": "int64",
        "outcome": "string",  # one of `outcomes.OUTCOMES`, or null when the test runner itself failed
        "passed": "bool",
    }


def grade_generations(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    generations: generation.Generations,
    num_workers: int,
    test_timeout_s: int,
) -> GenerationGrades:
    """Run LiveCodeBench's tests on every generation and name its outcome.

    Args:
        problems: The problems the generations answer, in any order.
        generations: The generations of `generate_code`.
        num_workers: The number of test processes.
        test_timeout_s: The time limit of each test, in seconds.

    Returns:
        GenerationGrades: One row per generation.

    Raises:
        ValueError: If a problem has no generation, or a generation answers none of the problems.
    """
    generations_by_problem = dict(
        list(generations.frame.sort_values("generation_index").groupby("question_id"))
    )
    problem_ids = {problem.question_id for problem in problems}
    if problem_ids != generations_by_problem.keys():
        raise ValueError(
            "The problems and the generations do not match, they differ in: "
            f"{sorted(problem_ids ^ generations_by_problem.keys())}"
        )
    # The evaluator returns its results in the order of the problems and of their generations
    generations_per_problem = [
        generations_by_problem[problem.question_id] for problem in problems
    ]
    _, results, metadata = compute_code_generation_metrics.codegen_metrics(
        [problem.get_evaluation_sample() for problem in problems],
        [list(frame["code"]) for frame in generations_per_problem],
        k_list=[1],
        num_process_evaluate=num_workers,
        timeout=test_timeout_s,
    )
    rows = []
    for problem_index, frame in enumerate(generations_per_problem):
        for row, test_results, test_metadata in zip(
            frame.to_dict("records"),
            results[problem_index],
            metadata[problem_index],
            strict=True,
        ):
            # A generation passes when every test passed, the rule of LiveCodeBench's own pass@k.
            passed = all(result > 0 for result in test_results)
            rows.append(
                {
                    "question_id": row["question_id"],
                    "generation_index": row["generation_index"],
                    "outcome": outcomes.classify_generation(
                        code=row["code"],
                        finish_reason=row["finish_reason"],
                        passed=passed,
                        metadata=json.loads(test_metadata),
                    ),
                    "passed": passed,
                }
            )
    return GenerationGrades.from_rows(rows)
