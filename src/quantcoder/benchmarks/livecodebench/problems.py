import json
from pathlib import Path

from lcb_runner.benchmarks.code_generation import CodeGenerationProblem


def load_problems(*, dataset_dir: Path, release_version: str) -> list[CodeGenerationProblem]:
    """Load the code generation problems of one LiveCodeBench release from a local dataset snapshot.

    Args:
        dataset_dir: The snapshot of `livecodebench/code_generation_lite`.
        release_version: The release, such as `release_v6`.

    Returns:
        list[CodeGenerationProblem]: The problems, ordered by id.
    """
    # The files each release is made of, as in the dataset's loading script. Releases are cumulative.
    release_files = {
        f'release_v{version}': [f'test{index if index > 1 else ""}.jsonl' for index in range(1, version + 1)]
        for version in range(1, 7)
    }
    problems = []
    for file_name in release_files[release_version]:
        with (dataset_dir / file_name).open() as file:
            problems.extend(CodeGenerationProblem(**json.loads(line)) for line in file if line.strip())
    return sorted(problems, key=lambda problem: problem.question_id)
