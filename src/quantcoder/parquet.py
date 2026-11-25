from pathlib import Path
from typing import ClassVar, Self

import pandas as pd


class ParquetTable:
    """A table saved as Parquet whose columns and dtypes are declared once, in `COLUMNS`."""

    # The file a run saves the table as, and the table's columns with their dtypes. Subclasses declare both.
    FILE_NAME: ClassVar[str]
    COLUMNS: ClassVar[dict[str, str]]

    def __init__(self, frame: pd.DataFrame) -> None:
        """Keep the declared columns of a frame, cast to their dtypes.

        Args:
            frame: A frame that has every column of `COLUMNS`.
        """
        self.frame = frame[list(self.COLUMNS)].astype(self.COLUMNS)

    def save(self, path: Path) -> None:
        """Write the table.

        Args:
            path: The Parquet file to write.
        """
        self.frame.to_parquet(path, index=False)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Read a table written by `save`.

        Args:
            path: The Parquet file to read.

        Returns:
            Self: The table.
        """
        return cls(pd.read_parquet(path))
