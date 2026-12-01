from __future__ import annotations

import ast
import json
from typing import TYPE_CHECKING

from quantcoder import tables

if TYPE_CHECKING:
    from lcb_runner.benchmarks import code_generation as code_generation_benchmark

# Why an answer failed, or `passed`.
FAILURE_TYPES = (
    "passed",
    "no_code",
    "syntax_error",
    "wrong_answer",
    "runtime_error",
    "time_limit",
    "runner_error",
)


class GeneratedAnswers(tables.ParquetTable):
    """Every sampled answer of one run, one row per problem and sample, before it is tested."""

    FILE_NAME = "generated_answers.parquet"
    COLUMNS = {
        "question_id": "string",
        "platform": "string",
        "difficulty": "string",
        "contest_date": "datetime64[ns]",
        "sample_index": "int64",
        "output": "string",
        "code": "string",
        "prompt_tokens": "int64",
        "completion_tokens": "int64",
        "finish_reason": "string",
    }


class Answers(tables.ParquetTable):
    """Every sampled answer of one run, one row per problem and sample, with its test result."""

    FILE_NAME = "answers.parquet"
    COLUMNS = GeneratedAnswers.COLUMNS | {
        "passed": "bool",
        "failure_type": "string",  # one of `FAILURE_TYPES`
    }


def evaluate_answers(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    answers: GeneratedAnswers,
    num_processes: int,
    timeout_s: int,
) -> Answers:
    """Run LiveCodeBench's tests on every answer and classify each failure.

    Args:
        problems: The problems, in the order `sample_answers` received them.
        answers: The answers of `sample_answers`.
        num_processes: The number of test processes.
        timeout_s: The time limit of each test, in seconds.

    Returns:
        Answers: The answers with `passed` and `failure_type`.
    """
    from lcb_runner.evaluation import compute_code_generation_metrics

    answers = answers.frame.sort_values(
        ["question_id", "sample_index"], ignore_index=True
    )
    codes_per_problem = answers.groupby("question_id", sort=True)["code"].apply(list)
    codes = [codes_per_problem[problem.question_id] for problem in problems]
    _, results, metadata = compute_code_generation_metrics.codegen_metrics(
        [problem.get_evaluation_sample() for problem in problems],
        codes,
        k_list=[1],
        num_process_evaluate=num_processes,
        timeout=timeout_s,
    )
    test_results = [
        tests
        for problem_index in range(len(problems))
        for tests in results[problem_index]
    ]
    test_metadata = [
        json.loads(entry) for problem_metadata in metadata for entry in problem_metadata
    ]
    # An answer passes when every test passed, the rule of LiveCodeBench's own pass@k.
    answers["passed"] = [all(result > 0 for result in tests) for tests in test_results]
    answers["failure_type"] = [
        _classify_failure(code=code, passed=passed, metadata=meta)
        for code, passed, meta in zip(
            answers["code"], answers["passed"], test_metadata, strict=True
        )
    ]
    return Answers(answers)


def _classify_failure(*, code: str, passed: bool, metadata: dict) -> str:
    """Name why an answer failed, from its code and LiveCodeBench's evaluation metadata.

    LiveCodeBench reports code that does not compile as a runtime error, so syntax errors
    are found here by parsing the code first.

    Args:
        code: The code extracted from the answer.
        passed: Whether every test passed.
        metadata: The evaluator's metadata for the answer, with an `error_code` when a test failed.

    Returns:
        str: One of `FAILURE_TYPES`.
    """
    if passed:
        return "passed"
    if not code.strip():
        return "no_code"
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    # The evaluator marks each test with True or a negative error code.
    error_codes = {
        -1: "time_limit",
        -2: "wrong_answer",
        -3: "time_limit",
        -4: "runtime_error",
        -5: "runner_error",
    }
    return error_codes.get(metadata.get("error_code"), "wrong_answer")
