import ast

# How a generation did on its tests: `passed`, or why it failed.
OUTCOMES = (
    "passed",
    "output_limit",
    "no_code",
    "syntax_error",
    "wrong_answer",
    "runtime_error",
    "time_limit",
)


def classify_generation(
    *, code: str, finish_reason: str, passed: bool, metadata: dict
) -> str | None:
    """Name how a generation did, from its code and LiveCodeBench's evaluation metadata.

    LiveCodeBench reports code that does not compile as a runtime error, so syntax errors
    are found here by parsing the code first.

    Args:
        code: The code extracted from the generation.
        finish_reason: Why the model stopped, `length` when the generation hit the output token cap.
        passed: Whether every test passed.
        metadata: The evaluator's metadata for the generation, with an `error_code` when a test failed.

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
