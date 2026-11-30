import ast
import json
from typing import Literal

import pandas as pd
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics

from quantcoder.benchmarks.livecodebench.generations import Generations


def grade_answers(
    *,
    problems: list[CodeGenerationProblem],
    answers: pd.DataFrame,
    num_processes: int,
    timeout_s: int,
) -> Generations:
    """Run LiveCodeBench's tests on every answer and classify each failure.

    Args:
        problems: The problems, in the order `sample_answers` received them.
        answers: The answers of `sample_answers`.
        num_processes: The number of test processes.
        timeout_s: The time limit of each test, in seconds.

    Returns:
        Generations: The answers with `passed` and `failure_type`.
    """
    answers = answers.sort_values(["question_id", "sample_index"], ignore_index=True)
    codes_per_problem = answers.groupby("question_id", sort=True)["code"].apply(list)
    codes = [codes_per_problem[problem.question_id] for problem in problems]
    _, results, metadata = codegen_metrics(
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
        classify_failure(code=code, passed=passed, metadata=meta)
        for code, passed, meta in zip(
            answers["code"], answers["passed"], test_metadata, strict=True
        )
    ]
    return Generations(answers)

#TODO: Why isn't it a private function? It is only used in this file. 
def classify_failure(
    *, code: str, passed: bool, metadata: dict
) -> Literal[
    "passed",
    "no_code",
    "syntax_error",
    "wrong_answer",
    "runtime_error",
    "time_limit",
    "runner_error",
]:
    """Name why an answer failed, from its code and LiveCodeBench's grading metadata.

    LiveCodeBench reports code that does not compile as a runtime error, so syntax errors
    are found here by parsing the code first.

    Args:
        code: The code extracted from the answer.
        passed: Whether every test passed.
        metadata: The grader's metadata for the answer, with an `error_code` when a test failed.

    Returns:
        str: Why the answer failed, or `passed`.
    """
    if passed:
        return "passed"
    if not code.strip():
        return "no_code"
    try:
        ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    # The grader marks each test with True or a negative error code.
    error_codes = {
        -1: "time_limit",
        -2: "wrong_answer",
        -3: "time_limit",
        -4: "runtime_error",
        -5: "runner_error",
    }
    return error_codes.get(metadata.get("error_code"), "wrong_answer")
