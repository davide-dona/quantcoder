from __future__ import annotations

from collections.abc import Callable
from concurrent import futures
from typing import TYPE_CHECKING

from quantcoder import config_schemas, tables

if TYPE_CHECKING:
    import openai
    from lcb_runner.benchmarks import code_generation as code_generation_benchmark


class Responses(tables.ParquetTable):
    """Every response of one run, one row per problem and response, before it is graded."""

    FILE_NAME = "responses.parquet"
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
    on_response: Callable[[], None],
) -> Responses:
    """Ask the server for `num_responses` responses to each problem, one request per response.

    Args:
        problems: The problems.
        client: The client of the server.
        model: The served model name.
        decoding: The decoding settings.
        max_output_tokens: The most tokens a response may have.
        num_responses: The number of responses per problem.
        seed: The seed the per-request seeds are derived from.
        num_workers: The number of requests in flight at once.
        on_response: Called after each response, to report progress.

    Returns:
        Responses: One row per response.
    """
    from lcb_runner import lm_styles
    from lcb_runner.prompts import code_generation as code_generation_prompts
    from lcb_runner.utils import extraction_utils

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
            "contest_date": problem.contest_date,
            "response_index": response_index,
            "output": output,
            "code": extraction_utils.extract_code(output, style),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "finish_reason": response.choices[0].finish_reason,
        }

    # One job for each response of each problem, run in parallel
    jobs = [
        (problem_index, response_index)
        for problem_index in range(len(problems))
        for response_index in range(num_responses)
    ]
    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        rows = list(executor.map(lambda job: respond(*job), jobs))
    return Responses.from_rows(rows)
