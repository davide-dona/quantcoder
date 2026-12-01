from collections.abc import Callable
from concurrent import futures

import openai
from lcb_runner import lm_styles
from lcb_runner.benchmarks import code_generation as code_generation_benchmark
from lcb_runner.prompts import code_generation as code_generation_prompts
from lcb_runner.utils import extraction_utils

from quantcoder import config_schemas
from quantcoder.benchmarks.livecodebench import answers as livecodebench_answers

# The prompt and the code extraction LiveCodeBench uses for chat models served behind an OpenAI API.
_STYLE = lm_styles.LMStyle.OpenAIChat


def sample_answers(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    client: openai.OpenAI,
    model: str,
    decoding: config_schemas.DecodingConfig,
    max_tokens: int,
    num_samples: int,
    seed: int,
    num_workers: int,
    on_answer: Callable[[], None],
) -> livecodebench_answers.GeneratedAnswers:
    """Ask the server for `num_samples` answers to each problem, one request per answer.

    Args:
        problems: The problems.
        client: The client of the server.
        model: The served model name.
        decoding: The decoding settings.
        max_tokens: The most tokens an answer may have.
        num_samples: The number of answers per problem.
        seed: The seed the per-request seeds are derived from.
        num_workers: The number of requests in flight at once.
        on_answer: Called after each answer, to report progress.

    Returns:
        GeneratedAnswers: One row per answer.
    """

    def answer(problem_index: int, sample_index: int) -> dict:
        """Ask the server for one answer to one problem."""
        # Retrieve the problem
        problem = problems[problem_index]
        # Request the answer from the server
        response = client.chat.completions.create(
            model=model,
            messages=code_generation_prompts.format_prompt_generation(problem, _STYLE),
            temperature=decoding.temperature,
            top_p=decoding.top_p,
            presence_penalty=decoding.presence_penalty,
            max_tokens=max_tokens,
            seed=seed + problem_index * num_samples + sample_index,
            extra_body={
                "top_k": decoding.top_k,
                "min_p": decoding.min_p,
                "repetition_penalty": decoding.repetition_penalty,
            },
        )
        on_answer()
        # Extract the answer from the response
        output = response.choices[0].message.content or ""
        return {
            "question_id": problem.question_id,
            "platform": problem.platform.value,
            "difficulty": problem.difficulty.value,
            "contest_date": problem.contest_date,
            "sample_index": sample_index,
            "output": output,
            "code": extraction_utils.extract_code(output, _STYLE),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "finish_reason": response.choices[0].finish_reason,
        }

    # Build the list of jobs, one for each sample of each problem.
    jobs = [
        (problem_index, sample_index)
        for problem_index in range(len(problems))
        for sample_index in range(num_samples)
    ]
    # Run the jobs in parallel, and collect the results.
    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        rows = list(executor.map(lambda job: answer(*job), jobs))
    return livecodebench_answers.GeneratedAnswers.from_rows(rows)
