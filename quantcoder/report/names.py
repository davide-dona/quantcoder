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
# The names of the benchmarks.
BENCHMARK_NAMES = {
    "livecodebench": "LiveCodeBench",
    "swe_bench": "SWE-bench Verified Mini",
}
# The names of the metrics that both tables and figures show, keyed by their column.
METRIC_NAMES = {
    "accuracy": "Accuracy",
    "perplexity": "Perplexity",
    "kl_divergence": "KL divergence",
    "token_flip_rate": "Token flip rate",
}
# The names of the errors of a LiveCodeBench generation, keyed like `OUTCOMES` without `passed`.
ERROR_NAMES = {
    "output_limit": "Output limit",
    "no_code": "No code",
    "syntax_error": "Syntax error",
    "wrong_answer": "Wrong answer",
    "runtime_error": "Runtime error",
    "time_limit": "Time limit",
}
# The names of the reasons the SWE-bench agent stopped, keyed like `EXIT_REASONS`.
EXIT_REASON_NAMES = {
    "submit": "Submit",
    "request_limit": "Request limit",
    "context_limit": "Context limit",
    "format_errors": "Format errors",
    "response_timeout": "Response timeout",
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
