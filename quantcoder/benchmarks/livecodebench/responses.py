from __future__ import annotations

import contextlib
import json
import pathlib
from collections.abc import Callable
from concurrent import futures
from typing import TYPE_CHECKING

from quantcoder import config_schemas, tables

if TYPE_CHECKING:
    import openai
    from lcb_runner.benchmarks import code_generation as code_generation_benchmark


class Responses(tables.JsonlTable):
    """Every response of one run, one row per problem and response, before it is graded."""

    FILE_NAME = "responses.jsonl"
    COLUMNS = {
        "question_id": "string",
        "platform": "string",
        "difficulty": "string",
        "contest_date": "datetime64[ns]",
        "response_index": "int64",  # which of the problem's responses, from 0
        "output": "string",
        "code": "string",
        "prompt_tokens": "int64",
        "completion_tokens": "int64",
        "finish_reason": "string",
    }


def generate_responses(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    client: openai.OpenAI,
    model: str,
    decoding: config_schemas.DecodingConfig,
    max_output_tokens: int,
    num_responses: int,
    seed: int,
    num_workers: int,
    work_dir: pathlib.Path,
    on_response: Callable[[], None],
) -> int:
    """Ask the server for `num_responses` responses to each problem, one request per response, appending each to the run.

    Args:
        problems: The problems.
        client: The client of the server.
        model: The served model name.
        decoding: The decoding settings.
        max_output_tokens: The most tokens a response may have.
        num_responses: The number of responses per problem.
        seed: The seed the per-request seeds are derived from.
        num_workers: The number of requests in flight at once.
        work_dir: The run's directory, whose saved responses are not asked again.
        on_response: Called after each response, to report progress.

    Returns:
        int: The number of responses saved, in this attempt or an earlier one.
    """
    from lcb_runner import lm_styles
    from lcb_runner.utils import extraction_utils

    # LiveCodeBench opens its few-shot examples relative to its repo root when the prompts are imported
    with contextlib.chdir(pathlib.Path(lm_styles.__file__).parents[1]):
        from lcb_runner.prompts import code_generation as code_generation_prompts

    # The prompt and the code extraction LiveCodeBench uses for chat models served behind an OpenAI API.
    style = lm_styles.LMStyle.OpenAIChat

    def respond(problem_index: int, response_index: int) -> dict:
        """Ask the server for one response to one problem."""
        problem = problems[problem_index]
        response = client.chat.completions.create(
            model=model,
            messages=code_generation_prompts.format_prompt_generation(problem, style),
            temperature=decoding.temperature,
            top_p=decoding.top_p,
            presence_penalty=decoding.presence_penalty,
            max_tokens=max_output_tokens,
            seed=seed + problem_index * num_responses + response_index,
            extra_body={
                "top_k": decoding.top_k,
                "min_p": decoding.min_p,
                "repetition_penalty": decoding.repetition_penalty,
            },
        )
        on_response()
        output = response.choices[0].message.content or ""
        return {
            "question_id": problem.question_id,
            "platform": problem.platform.value,
            "difficulty": problem.difficulty.value,
            "contest_date": problem.contest_date.isoformat(),
            "response_index": response_index,
            "output": output,
            "code": extraction_utils.extract_code(output, style),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "finish_reason": response.choices[0].finish_reason,
        }

    # Drop a last response left unfinished by a killed run, and read the saved ones
    path = work_dir / Responses.FILE_NAME
    path.touch()
    text = path.read_text()
    path.write_text(text[: text.rfind("\n") + 1])
    saved = Responses.load(path).frame
    done = set(zip(saved["question_id"], saved["response_index"], strict=True))

    # One job for each response of each problem not saved yet, run in parallel
    jobs = [
        (problem_index, response_index)
        for problem_index in range(len(problems))
        for response_index in range(num_responses)
        if (problems[problem_index].question_id, response_index) not in done
    ]
    with (
        futures.ThreadPoolExecutor(max_workers=num_workers) as executor,
        path.open("a", buffering=1) as file,
    ):
        submitted = {executor.submit(respond, *job): job for job in jobs}
        for future in futures.as_completed(submitted):
            if error := future.exception():
                problem_index, response_index = submitted[future]
                print(
                    f"  {problems[problem_index].question_id} response {response_index} failed: {error}",
                    flush=True,
                )
            else:
                file.write(json.dumps(future.result()) + "\n")
    return len(Responses.load(path).frame)
