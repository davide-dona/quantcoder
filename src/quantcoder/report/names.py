from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from quantcoder.model_variants import BASELINE_METHOD


@dataclass(frozen=True, slots=True)
class Names:
    """The LaTeX macro calls that display base models, methods and precisions.

    The report writes only macro calls; the paper defines what each macro prints, so a
    name changes without rerunning the report. The order of each mapping is the order of
    the rows in every table and of the series in the figure.
    """

    model_macros: Mapping[str, str]  # base model id, such as `qwen3.5-4b`, to its macro name
    method_macros: Mapping[str, str]  # quantization method id, `bf16` included, to its macro name

    @property
    def quantized_methods(self) -> list[str]:
        """The quantization methods other than the BF16 baseline, in display order."""
        return [method for method in self.method_macros if method != BASELINE_METHOD]

    def model(self, base_model: str) -> str:
        """Return the macro call that displays a base model.

        Args:
            base_model: The base model id, such as `qwen3.5-4b`.

        Returns:
            str: For example `\\qwenFourB`.
        """
        return '\\' + self.model_macros[base_model]

    def method(self, quantization_method: str) -> str:
        """Return the macro call that displays a quantization method.

        Args:
            quantization_method: The method id, such as `gptq`, or `bf16` for the baseline.

        Returns:
            str: For example `\\gptq`.
        """
        return '\\' + self.method_macros[quantization_method]

    def precision(self, quantization: tuple[str, int | None]) -> str:
        """Return the macro call that displays a weight precision.

        Args:
            quantization: The quantization method id and its bit width, None for the baseline.

        Returns:
            str: The baseline's method, such as `\\bfsixteen`, or `\\wbits{4}` for a quantized variant.
        """
        quantization_method, bits = quantization
        if bits is None:
            return self.method(quantization_method)
        return f'\\wbits{{{bits}}}'

    def quantizations(self, results: pd.DataFrame) -> list[tuple[str, int | None]]:
        """List the quantizations with results, in display order: the baseline, then from the most bits to the fewest.

        The methods at one bit width follow the order of `method_macros`.

        Args:
            results: One row per variant, with the identity columns.

        Returns:
            list[tuple[str, int | None]]: The method id and bit width of each, None for the baseline.
        """
        ordered = self._sorted(results).drop_duplicates(['quantization_method', 'bits'])
        return [
            (method, None if pd.isna(bits) else int(bits))
            for method, bits in zip(ordered['quantization_method'], ordered['bits'], strict=True)
        ]

    def in_order(self, results: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        """Split the variant results by base model, each in the order of `quantizations`.

        Args:
            results: One row per variant, with the identity columns.

        Returns:
            list[tuple[str, pd.DataFrame]]: The base model id and its rows, for each base model
                with results, in the order of `model_macros`.
        """
        ordered = self._sorted(results)
        return [
            (base_model, rows)
            for base_model in self.model_macros
            if not (rows := ordered[ordered['base_model'] == base_model]).empty
        ]

    def _sorted(self, results: pd.DataFrame) -> pd.DataFrame:
        """Sort variants with the baseline first, then by bit width from most to fewest, then by method."""
        method_rank = {method: rank for rank, method in enumerate(self.method_macros)}
        return (
            results.assign(
                _bits=results['bits'].fillna(0).astype(int),
                _method=results['quantization_method'].map(method_rank),
            )
            .sort_values(['is_baseline', '_bits', '_method'], ascending=[False, False, True])
            .drop(columns=['_bits', '_method'])
        )
