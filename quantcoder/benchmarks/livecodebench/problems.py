import datetime
import json

from lcb_runner.benchmarks import code_generation as code_generation_benchmark

from quantcoder import config_schemas, hub


def load_problems(
    problems: config_schemas.LiveCodeBenchProblemsConfig,
) -> list[code_generation_benchmark.CodeGenerationProblem]:
    """Load the LiveCodeBench code generation problems whose contest date falls in a window.

    Args:
        problems: The dataset revision and the window's first and last contest dates, both kept.

    Returns:
        list[CodeGenerationProblem]: The problems in the window, ordered by id.
    """
    dataset_dir = hub.download_dataset(
        hf_id=problems.hf_id, revision=problems.revision, allow_patterns="*.jsonl"
    )
    problem_files = sorted(dataset_dir.glob("test*.jsonl"))
    if not problem_files:
        raise FileNotFoundError(f"No LiveCodeBench problem files in {dataset_dir}")
    start_date = datetime.date.fromisoformat(problems.start_date)
    end_date = datetime.date.fromisoformat(problems.end_date)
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
