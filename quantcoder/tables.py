import abc
import json
import pathlib
from typing import Any, ClassVar, Self

import pandas as pd


class Table(abc.ABC):
    """A saved table whose columns and dtypes are declared once, in `COLUMNS`."""

    # The file a run saves the table as, and the table's columns with their dtypes. Subclasses declare both.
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

    @abc.abstractmethod
    def save(self, path: pathlib.Path) -> None:
        """Write the table.

        Args:
            path: The file to write.
        """

    @classmethod
    @abc.abstractmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a table written by `save`.

        Args:
            path: The file to read.

        Returns:
            Self: The table.
        """


class ParquetTable(Table):
    """A table saved as Parquet."""

    def save(self, path: pathlib.Path) -> None:
        """Write the table.

        Args:
            path: The Parquet file to write.
        """
        self.frame.to_parquet(path, index=False)

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a table written by `save`.

        Args:
            path: The Parquet file to read.

        Returns:
            Self: The table.
        """
        return cls(pd.read_parquet(path))


class JsonlTable(Table):
    """A table saved as JSONL, one JSON object per row.

    Its writer may append rows one at a time, so every row written before the writer is
    killed stays readable. A column missing from every row is read as all null.
    """

    def save(self, path: pathlib.Path) -> None:
        """Write the table.

        Args:
            path: The JSONL file to write.
        """
        self.frame.to_json(path, orient="records", lines=True)

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a table written by `save` or appended to row by row.

        Args:
            path: The JSONL file to read.

        Returns:
            Self: The table.
        """
        return cls.from_rows(
            [json.loads(line) for line in path.read_text().splitlines() if line]
        )


class JsonRowTable(Table):
    """A table of a single row, saved as one JSON object."""

    def save(self, path: pathlib.Path) -> None:
        """Write the table.

        Args:
            path: The JSON file to write.
        """
        path.write_text(self.frame.iloc[0].to_json(indent=2) + "\n")

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a table written by `save`.

        Args:
            path: The JSON file to read.

        Returns:
            Self: The table.
        """
        return cls.from_rows([json.loads(path.read_text())])


class CsvTable(Table):
    """A table saved as CSV, for reading by eye or in a spreadsheet."""

    def save(self, path: pathlib.Path) -> None:
        """Write the table.

        Args:
            path: The CSV file to write.
        """
        self.frame.to_csv(path, index=False)

    @classmethod
    def load(cls, path: pathlib.Path) -> Self:
        """Read a table written by `save`.

        Args:
            path: The CSV file to read.

        Returns:
            Self: The table.
        """
        return cls(pd.read_csv(path))
