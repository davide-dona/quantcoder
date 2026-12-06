from quantcoder import model_variants

# The order of the blocks of rows in every table and of the colors in every figure.
MODEL_NAMES = {
    "qwen3.5-4b": "Qwen3.5-4B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.5-27b": "Qwen3.5-27B",
}
# The order of the methods at one bit width.
METHOD_NAMES = {model_variants.BASELINE_METHOD: "BF16", "gptq": "GPTQ", "awq": "AWQ"}
QUANTIZED_METHODS = [
    method for method in METHOD_NAMES if method != model_variants.BASELINE_METHOD
]
# The names of the outcomes of a LiveCodeBench response, keyed like `OUTCOMES`.
OUTCOME_NAMES = {
    "passed": "Pass",
    "output_limit": "Cut",
    "no_code": "No code",
    "syntax_error": "Syntax",
    "wrong_answer": "Wrong",
    "runtime_error": "Runtime",
    "time_limit": "Timeout",
    "runner_error": "Runner",
}
# The names of the reasons the SWE-bench agent stopped, keyed like `EXIT_REASONS`.
EXIT_REASON_NAMES = {
    "submit": "Submit",
    "call_limit": "Call limit",
    "context_limit": "Context",
    "format_errors": "Format",
    "error": "Error",
    "other": "Other",
}


def precision_name(bits: int) -> str:
    """Return the name of a quantized variant's weight precision.

    Args:
        bits: The bit width of the weights.

    Returns:
        str: The name, such as `W4`.
    """
    return f"W{bits}"
