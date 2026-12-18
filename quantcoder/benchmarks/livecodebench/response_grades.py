from __future__ import annotations

import ast
import json
from typing import TYPE_CHECKING

from quantcoder import tables

if TYPE_CHECKING:
    from lcb_runner.benchmarks import code_generation as code_generation_benchmark

    from quantcoder.benchmarks.livecodebench import responses as livecodebench_responses

# How a response did on its tests: `passed`, or why it failed.
OUTCOMES = (
    "passed",
    "output_limit",
    "no_code",
    "syntax_error",
    "wrong_answer",
    "runtime_error",
    "time_limit",
)


class ResponseGrades(tables.ParquetTable):
    """The grade of every response of one run, one row per problem and response."""

    FILE_NAME = "response_grades.parquet"
    COLUMNS = {
        "question_id": "string",
        "response_index": "int64",
        "outcome": "string",  # one of `OUTCOMES`, or null when the test runner itself failed
        "passed": "bool",
    }


def grade_responses(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    responses: livecodebench_responses.Responses,
    num_workers: int,
    test_timeout_s: int,
) -> ResponseGrades:
    """Run LiveCodeBench's tests on every response and name its outcome.

    Args:
        problems: The problems, in the order `generate_responses` received them.
        responses: The responses of `generate_responses`.
        num_workers: The number of test processes.
        test_timeout_s: The time limit of each test, in seconds.

    Returns:
        ResponseGrades: One row per response.
    """
    from lcb_runner.evaluation import compute_code_generation_metrics

    grades = responses.frame.sort_values(
        ["question_id", "response_index"], ignore_index=True
    )
    codes_per_problem = grades.groupby("question_id", sort=True)["code"].apply(list)
    codes = [codes_per_problem[problem.question_id] for problem in problems]
    _, results, metadata = compute_code_generation_metrics.codegen_metrics(
        [problem.get_evaluation_sample() for problem in problems],
        codes,
        k_list=[1],
        num_process_evaluate=num_workers,
        timeout=test_timeout_s,
    )
    test_results = [
        tests
        for problem_index in range(len(problems))
        for tests in results[problem_index]
    ]
    test_metadata = [
        json.loads(entry) for problem_metadata in metadata for entry in problem_metadata
    ]
    # A response passes when every test passed, the rule of LiveCodeBench's own pass@k.
    grades["passed"] = [all(result > 0 for result in tests) for tests in test_results]
    grades["outcome"] = [
        _outcome(code=code, finish_reason=reason, passed=passed, metadata=meta)
        for code, reason, passed, meta in zip(
            grades["code"],
            grades["finish_reason"],
            grades["passed"],
            test_metadata,
            strict=True,
        )
    ]
    return ResponseGrades(grades)


def _outcome(
    *, code: str, finish_reason: str, passed: bool, metadata: dict
) -> str | None:
    """Name how a response did, from its code and LiveCodeBench's evaluation metadata.

    LiveCodeBench reports code that does not compile as a runtime error, so syntax errors
    are found here by parsing the code first.

    Args:
        code: The code extracted from the response.
        finish_reason: Why generation stopped, `length` when the response hit the output token cap.
        passed: Whether every test passed.
        metadata: The evaluator's metadata for the response, with an `error_code` when a test failed.

    Returns:
        str | None: One of `OUTCOMES`, or None when the test runner itself failed, which says
            nothing about the code.
    """
    if passed:
        return "passed"
    if not code.strip():
        return "output_limit" if finish_reason == "length" else "no_code"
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
        -5: None,
    }
    return error_codes.get(metadata.get("error_code"), "wrong_answer")
