import json
from datetime import date, datetime

from lcb_runner.benchmarks.code_generation import CodeGenerationProblem

from quantcoder.config import LiveCodeBenchProblemsConfig
from quantcoder.hub import download_dataset


def load_problems(problems: LiveCodeBenchProblemsConfig) -> list[CodeGenerationProblem]:
    """Load the LiveCodeBench code generation problems whose contest date falls in a window.

    Every problem file of the dataset's revision is read, so the revision decides which
    releases the problems can come from. A problem is built, which decodes its private
    tests, only once its date is known to fall in the window.

    Args:
        problems: The dataset revision and the window's first and last contest dates, both kept.

    Returns:
        list[CodeGenerationProblem]: The problems in the window, ordered by id.
    """
    dataset_dir = download_dataset(
        hf_id=problems.hf_id, revision=problems.revision, allow_patterns="*.jsonl"
    )
    problem_files = sorted(dataset_dir.glob("test*.jsonl"))
    if not problem_files:
        raise FileNotFoundError(f"No LiveCodeBench problem files in {dataset_dir}")
    start_date = date.fromisoformat(problems.start_date)
    end_date = date.fromisoformat(problems.end_date)
    in_window = []
    for path in problem_files:
        with path.open() as file:
            for line in file:
                if not line.strip():
                    continue
                row = json.loads(line)
                contest_date = datetime.fromisoformat(row["contest_date"]).date()
                if start_date <= contest_date <= end_date:
                    in_window.append(CodeGenerationProblem(**row))
    return sorted(in_window, key=lambda problem: problem.question_id)
