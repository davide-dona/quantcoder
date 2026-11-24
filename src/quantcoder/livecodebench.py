import ast
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from lcb_runner.benchmarks.code_generation import CodeGenerationProblem
from lcb_runner.evaluation.compute_code_generation_metrics import codegen_metrics
from lcb_runner.lm_styles import LMStyle
from lcb_runner.prompts.code_generation import format_prompt_generation
from lcb_runner.utils.extraction_utils import extract_code
from openai import OpenAI

from quantcoder.parquet import ParquetTable

# The files of `livecodebench/code_generation_lite` each release is made of, as in the
# dataset's loading script. Releases are cumulative.
RELEASE_FILES = {
    f'release_v{version}': [f'test{index if index > 1 else ""}.jsonl' for index in range(1, version + 1)]
    for version in range(1, 7)
}

# The prompt and the code extraction LiveCodeBench uses for chat models served behind an OpenAI API.
_STYLE = LMStyle.OpenAIChat

# LiveCodeBench's grader marks each test with True or a negative error code.
_ERROR_CODES = {-1: 'time_limit', -2: 'wrong_answer', -3: 'time_limit', -4: 'runtime_error', -5: 'runner_error'}

FAILURE_TYPES = ('passed', 'no_code', 'syntax_error', 'wrong_answer', 'runtime_error', 'time_limit', 'runner_error')


@dataclass(frozen=True, slots=True)
class DecodingSettings:
    """The decoding settings each request of one run carries."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float
    max_tokens: int


class Generations(ParquetTable):
    """The table of every sampled answer of one run, one row per problem and sample, with its grade."""

    COLUMNS = {
        'question_id': 'string',
        'platform': 'string',
        'difficulty': 'string',
        'contest_date': 'datetime64[ns]',
        'sample_index': 'int64',
        'output': 'string',
        'code': 'string',
        'prompt_tokens': 'int64',
        'completion_tokens': 'int64',
        'finish_reason': 'string',
        'passed': 'bool',
        'failure_type': 'string',  # one of FAILURE_TYPES
    }


def load_problems(*, dataset_dir: Path, release_version: str) -> list[CodeGenerationProblem]:
    """Load the code generation problems of one LiveCodeBench release from a local dataset snapshot.

    Args:
        dataset_dir: The snapshot of `livecodebench/code_generation_lite`.
        release_version: The release, such as `release_v6`.

    Returns:
        list[CodeGenerationProblem]: The problems, ordered by id.
    """
    problems = []
    for file_name in RELEASE_FILES[release_version]:
        with (dataset_dir / file_name).open() as file:
            problems.extend(CodeGenerationProblem(**json.loads(line)) for line in file if line.strip())
    return sorted(problems, key=lambda problem: problem.question_id)


def sample_answers(
    *,
    problems: list[CodeGenerationProblem],
    client: OpenAI,
    model: str,
    decoding: DecodingSettings,
    num_samples: int,
    seed: int,
    num_workers: int,
    on_answer: Callable[[], None],
) -> pd.DataFrame:
    """Ask the server for `num_samples` answers to each problem, one request per answer.

    One request per answer gives the token count of each answer. Each request carries its
    own seed, derived from the problem and sample index, so a run can be repeated.

    Args:
        problems: The problems.
        client: The client of the server.
        model: The served model name.
        decoding: The decoding settings.
        num_samples: The number of answers per problem.
        seed: The seed the per-request seeds are derived from.
        num_workers: The number of requests in flight at once.
        on_answer: Called after each answer, to report progress.

    Returns:
        pd.DataFrame: One row per answer with the problem's fields, `sample_index`, `output`,
            `code`, `prompt_tokens`, `completion_tokens` and `finish_reason`.
    """

    def answer(problem_index: int, sample_index: int) -> dict:
        problem = problems[problem_index]
        response = client.chat.completions.create(
            model=model,
            messages=format_prompt_generation(problem, _STYLE),
            temperature=decoding.temperature,
            top_p=decoding.top_p,
            presence_penalty=decoding.presence_penalty,
            max_tokens=decoding.max_tokens,
            seed=seed + problem_index * num_samples + sample_index,
            extra_body={
                'top_k': decoding.top_k,
                'min_p': decoding.min_p,
                'repetition_penalty': decoding.repetition_penalty,
            },
        )
        on_answer()
        output = response.choices[0].message.content or ''
        return {
            'question_id': problem.question_id,
            'platform': problem.platform.value,
            'difficulty': problem.difficulty.value,
            'contest_date': problem.contest_date,
            'sample_index': sample_index,
            'output': output,
            'code': extract_code(output, _STYLE),
            'prompt_tokens': response.usage.prompt_tokens,
            'completion_tokens': response.usage.completion_tokens,
            'finish_reason': response.choices[0].finish_reason,
        }

    jobs = [
        (problem_index, sample_index) for problem_index in range(len(problems)) for sample_index in range(num_samples)
    ]
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        rows = list(executor.map(lambda job: answer(*job), jobs))
    return pd.DataFrame(rows)


def grade_answers(
    *, problems: list[CodeGenerationProblem], answers: pd.DataFrame, num_processes: int, timeout_s: int
) -> Generations:
    """Run LiveCodeBench's tests on every answer and classify each failure.

    Args:
        problems: The problems, in the order `sample_answers` received them.
        answers: The answers of `sample_answers`.
        num_processes: The number of test processes.
        timeout_s: The time limit of each test, in seconds.

    Returns:
        Generations: The answers with `passed` and `failure_type`.
    """
    answers = answers.sort_values(['question_id', 'sample_index'], ignore_index=True)
    codes_per_problem = answers.groupby('question_id', sort=True)['code'].apply(list)
    codes = [codes_per_problem[problem.question_id] for problem in problems]
    _, results, metadata = codegen_metrics(
        [problem.get_evaluation_sample() for problem in problems],
        codes,
        k_list=[1],
        num_process_evaluate=num_processes,
        timeout=timeout_s,
    )
    test_results = [tests for problem_index in range(len(problems)) for tests in results[problem_index]]
    test_metadata = [json.loads(entry) for problem_metadata in metadata for entry in problem_metadata]
    # An answer passes when every test passed, the rule of LiveCodeBench's own pass@k.
    answers['passed'] = [all(result > 0 for result in tests) for tests in test_results]
    answers['failure_type'] = [
        classify_failure(code=code, passed=passed, metadata=meta)
        for code, passed, meta in zip(answers['code'], answers['passed'], test_metadata, strict=True)
    ]
    return Generations(answers)


def classify_failure(*, code: str, passed: bool, metadata: dict) -> str:
    """Name why an answer failed, from its code and LiveCodeBench's grading metadata.

    LiveCodeBench reports code that does not compile as a runtime error, so syntax errors
    are found here by parsing the code first.

    Args:
        code: The code extracted from the answer.
        passed: Whether every test passed.
        metadata: The grader's metadata for the answer, with an `error_code` when a test failed.

    Returns:
        str: One of `FAILURE_TYPES`.
    """
    if passed:
        return 'passed'
    if not code.strip():
        return 'no_code'
    try:
        ast.parse(code)
    except SyntaxError:
        return 'syntax_error'
    return _ERROR_CODES.get(metadata.get('error_code'), 'wrong_answer')
