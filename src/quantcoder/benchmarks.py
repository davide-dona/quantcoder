from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

from evalplus.data import get_human_eval_plus, get_human_eval_plus_hash, get_mbpp_plus, get_mbpp_plus_hash
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.evaluate import check_correctness, get_groundtruth

# The name EvalPlus gives each benchmark. Its test runner selects task-specific output checks by it.
_EVALPLUS_DATASETS = {'humaneval_plus': 'humaneval', 'mbpp_plus': 'mbpp'}


class TestStatus(NamedTuple):
    """EvalPlus verdicts, each one of pass, fail, or timeout."""

    base: str  # on the tests of the original benchmark
    plus: str  # on the additional EvalPlus tests


def load_problems(*, benchmark: str) -> dict[str, dict]:
    """Return the EvalPlus problems of a benchmark, keyed by task id, in benchmark order."""
    if benchmark == 'humaneval_plus':
        return get_human_eval_plus()
    if benchmark == 'mbpp_plus':
        return get_mbpp_plus()
    raise ValueError(f'Unknown benchmark {benchmark!r}, expected one of {sorted(_EVALPLUS_DATASETS)}')


def load_expected_outputs(*, benchmark: str, problems: dict[str, dict]) -> dict[str, dict]:
    """Return, per task, the outputs and running times of the reference solution on every test input."""
    if benchmark == 'humaneval_plus':
        return get_groundtruth(problems, get_human_eval_plus_hash(), [])
    return get_groundtruth(problems, get_mbpp_plus_hash(), MBPP_OUTPUT_NOT_NONE_TASKS)


def run_tests(
    *,
    benchmark: str,
    problems: dict[str, dict],
    expected_outputs: dict[str, dict],
    solutions: dict[str, str],
    num_workers: int,
    min_time_limit: float,
    gt_time_limit_factor: float,
) -> dict[str, TestStatus]:
    """Execute each solution against the tests of its task, in parallel sandboxed processes."""
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            task_id: executor.submit(
                check_correctness,
                _EVALPLUS_DATASETS[benchmark],
                0,
                problems[task_id],
                solution,
                expected_outputs[task_id],
                base_only=False,
                fast_check=True,
                min_time_limit=min_time_limit,
                gt_time_limit_factor=gt_time_limit_factor,
            )
            for task_id, solution in solutions.items()
        }
        verdicts = {task_id: future.result() for task_id, future in futures.items()}
    return {
        task_id: TestStatus(base=verdict['base'][0], plus=verdict['plus'][0]) for task_id, verdict in verdicts.items()
    }
