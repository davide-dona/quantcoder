import contextlib
import dataclasses
import pathlib
from concurrent import futures

import openai
import tqdm
from lcb_runner import lm_styles
from lcb_runner.benchmarks import code_generation as code_generation_benchmark
from lcb_runner.utils import extraction_utils

from quantcoder.benchmarks.livecodebench import responses as livecodebench_responses
from quantcoder.serving import decoding as vllm_decoding


@dataclasses.dataclass
class LiveCodeBenchRun:
    """One way of asking a variant for responses to the problems.

    Attributes:
        name: The run's name, which tells apart the runs of one variant.
        num_responses: The number of responses per problem.
        decoding: The decoding settings of every request.
    """

    name: str
    num_responses: int
    decoding: vllm_decoding.Decoding


def generate_responses(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    client: openai.OpenAI,
    model: str,
    decoding: vllm_decoding.Decoding,
    max_output_tokens: int,
    num_responses: int,
    seed: int,
    num_workers: int,
) -> livecodebench_responses.Responses:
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

    Returns:
        Responses: One row per problem and response.
    """
    # LiveCodeBench opens its few-shot examples relative to its repo root when the prompts are imported
    with contextlib.chdir(pathlib.Path(lm_styles.__file__).parents[1]):
        from lcb_runner.prompts import code_generation as code_generation_prompts

    # The prompt and the code extraction LiveCodeBench uses for chat models served behind an OpenAI API.
    style = lm_styles.LMStyle.OpenAIChat

    def respond(job: tuple[int, int]) -> dict:
        """Ask the server for one response to one problem."""
        problem_index, response_index = job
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
        output = response.choices[0].message.content or ""
        return {
            "question_id": problem.question_id,
            "response_index": response_index,
            "output": output,
            "code": extraction_utils.extract_code(output, style),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "finish_reason": response.choices[0].finish_reason,
        }

    # One job for each response of each problem, run in parallel. A failed request stops the run
    jobs = [
        (problem_index, response_index)
        for problem_index in range(len(problems))
        for response_index in range(num_responses)
    ]
    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        responses = tqdm.tqdm(
            executor.map(respond, jobs), total=len(jobs), unit="response"
        )
        return livecodebench_responses.Responses.from_rows(list(responses))
