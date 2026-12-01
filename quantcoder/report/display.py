import pandas as pd

from quantcoder.model_variants import BASELINE_METHOD

# The order of the column groups in every table and of the colors in the figure.
MODEL_NAMES = {
    "qwen3.5-4b": "Qwen3.5-4B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "qwen3.5-27b": "Qwen3.5-27B",
}
# The order of the methods at one bit width.
METHOD_NAMES = {BASELINE_METHOD: "BF16", "gptq": "GPTQ", "awq": "AWQ"}
QUANTIZED_METHODS = [method for method in METHOD_NAMES if method != BASELINE_METHOD]


def sorted_variants(results: pd.DataFrame) -> pd.DataFrame:
    """Sort variants with the baseline first, then by bit width from most to fewest, then by method.

    Args:
        results: One row per variant, with the identity columns.

    Returns:
        pd.DataFrame: The same rows, sorted.
    """
    method_rank = {method: rank for rank, method in enumerate(METHOD_NAMES)}
    return (
        results.assign(
            _bits=results["bits"].fillna(0).astype(int),
            _method=results["quantization_method"].map(method_rank),
        )
        .sort_values(
            ["is_baseline", "_bits", "_method"], ascending=[False, False, True]
        )
        .drop(columns=["_bits", "_method"])
    )


def precision_of(row: pd.Series) -> int | None:
    """Return a variant's bit width, None for the BF16 baseline.

    Args:
        row: One variant, with the identity columns.

    Returns:
        int | None: The bit width.
    """
    return None if row["is_baseline"] else int(row["bits"])


# Short names of the outcomes of a LiveCodeBench answer and of why the SWE agent stopped.
FAILURE_TYPE_NAMES = {
    "passed": "Pass",
    "no_code": "No code",
    "syntax_error": "Syntax",
    "wrong_answer": "Wrong",
    "runtime_error": "Runtime",
    "time_limit": "Timeout",
    "runner_error": "Runner",
}
EXIT_REASON_NAMES = {
    "submit": "Submit",
    "call_limit": "Call limit",
    "context_limit": "Context",
    "format_errors": "Format",
    "error": "Error",
    "other": "Other",
}
