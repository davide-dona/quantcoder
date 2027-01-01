import dataclasses
import datetime
import json
import pathlib

import huggingface_hub
from lcb_runner.benchmarks import code_generation as code_generation_benchmark


@dataclasses.dataclass
class ProblemSet:
    """The LiveCodeBench problems of one contest window.

    Attributes:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        start_date: The first contest date kept, as `YYYY-MM-DD`.
        end_date: The last contest date kept, as `YYYY-MM-DD`.
    """

    hf_id: str
    revision: str
    start_date: str
    end_date: str


def load_problems(
    problem_set: ProblemSet,
) -> list[code_generation_benchmark.CodeGenerationProblem]:
    """Load the LiveCodeBench code generation problems whose contest date falls in a window.

    Args:
        problem_set: The dataset and its contest window.

    Returns:
        list[CodeGenerationProblem]: The problems in the window, ordered by id.
    """
    dataset_dir = pathlib.Path(
        huggingface_hub.snapshot_download(
            problem_set.hf_id,
            repo_type="dataset",
            revision=problem_set.revision,
            allow_patterns="*.jsonl",
        )
    )
    problem_files = sorted(dataset_dir.glob("test*.jsonl"))
    if not problem_files:
        raise FileNotFoundError(f"No LiveCodeBench problem files in {dataset_dir}")
    start_date = datetime.date.fromisoformat(problem_set.start_date)
    end_date = datetime.date.fromisoformat(problem_set.end_date)
    in_window = []
    for path in problem_files:
        with path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                # Parse the problem and check if its contest date is in the window
                row = json.loads(line)
                contest_date = datetime.datetime.fromisoformat(
                    row["contest_date"]
                ).date()
                # If the contest date is in the window, add it to the list
                if start_date <= contest_date <= end_date:
                    in_window.append(
                        code_generation_benchmark.CodeGenerationProblem(**row)
                    )
    return sorted(in_window, key=lambda problem: problem.question_id)
