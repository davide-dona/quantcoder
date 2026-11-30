import json
from pathlib import Path
from typing import Any


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write a dictionary as indented JSON.

    Args:
        path: The file to write.
        value: The dictionary to write.
    """
    path.write_text(json.dumps(value, indent=2) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    """Read a JSON file.

    Args:
        path: The file to read.

    Returns:
        dict[str, Any]: Its content.
    """
    return json.loads(path.read_text())
