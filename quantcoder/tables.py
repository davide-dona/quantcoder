import json
import pathlib
from typing import Any, ClassVar, Self

import pandas as pd


class Table:
    """A table a stage saves as JSONL, one JSON object per row, with its columns declared once.

    A subclass declares `FILE_NAME`, the file in the output directory, and `COLUMNS`, the
    columns with their dtypes.
    """

    FILE_NAME: ClassVar[str]
    COLUMNS: ClassVar[dict[str, str]]

    def __init__(self, frame: pd.DataFrame) -> None:
        """Keep the declared columns of a frame, cast to their dtypes.

        Args:
            frame: A frame that has every column of `COLUMNS`.
        """
        self.frame = frame[list(self.COLUMNS)].astype(self.COLUMNS)

    @classmethod
    def from_rows(cls, rows: list[dict[str, Any]]) -> Self:
        """Build the table from one dictionary per row.

        Args:
            rows: The rows, keyed by column. A column missing from a row is read as null.

        Returns:
            Self: The table.
        """
        return cls(pd.DataFrame(rows, columns=list(cls.COLUMNS)))

    @classmethod
    def stack(cls, parts: list[Self]) -> Self:
        """Stack the rows of several tables into one.

        Args:
            parts: The tables, in order. Without any, the stacked table has no rows.

        Returns:
            Self: The table.
        """
        if not parts:
            return cls.from_rows([])
        return cls(pd.concat([part.frame for part in parts], ignore_index=True))

    def save(self, output_dir: pathlib.Path) -> None:
        """Write the table into a stage output.

        Args:
            output_dir: The directory the stage writes its files into.
        """
        # 15 decimals, the most pandas writes, as its default of 10 would round the results
        self.frame.to_json(
            output_dir / self.FILE_NAME,
            orient="records",
            lines=True,
            double_precision=15,
        )

    @classmethod
    def load(cls, output_dir: pathlib.Path) -> Self:
        """Read the table of a stage output.

        Args:
            output_dir: The directory of the stage output.

        Returns:
            Self: The table.
        """
        lines = (output_dir / cls.FILE_NAME).read_text().split("\n")
        return cls.from_rows([json.loads(line) for line in lines if line])
