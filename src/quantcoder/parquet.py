from pathlib import Path
from typing import ClassVar, Self

import pandas as pd


class ParquetTable:
    """A table saved as Parquet whose columns and dtypes are declared once, in `COLUMNS`.

    Each subclass declares the schema of one file. Building, saving and loading all go
    through `COLUMNS`, so a renamed or missing column fails at once.
    """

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
