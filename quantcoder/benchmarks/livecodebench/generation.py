import contextlib
import dataclasses
import pathlib
from concurrent import futures

import openai
import tqdm
from lcb_runner import lm_styles
from lcb_runner.benchmarks import code_generation as code_generation_benchmark
from lcb_runner.utils import extraction_utils

from quantcoder import tables
from quantcoder.serving import decoding as vllm_decoding


@dataclasses.dataclass
class GenerationSetup:
    """One way of drawing generations from a variant for the problems.

    Attributes:
        name: The setup's name, which tells apart the outputs of one variant.
        num_generations: The number of generations per problem.
        decoding: The decoding settings of every request.
    """

    name: str
    num_generations: int
    decoding: vllm_decoding.Decoding


class Generations(tables.Table):
    """Every generation of one variant and setup, one row per problem and generation, before it is graded."""

    FILE_NAME = "generations.jsonl"
    COLUMNS = {
        "question_id": "string",
        # Index of the generation.
        "generation_index": "int64",
        "output": "string",
        "code": "string",
        "prompt_tokens": "int64",
        "completion_tokens": "int64",
        "finish_reason": "string",
    }


def generate_code(
    *,
    problems: list[code_generation_benchmark.CodeGenerationProblem],
    client: openai.OpenAI,
    served_model_name: str,
    decoding: vllm_decoding.Decoding,
    max_output_tokens: int,
    num_generations: int,
    seed: int,
    num_workers: int,
) -> Generations:
    """Ask the server for `num_generations` generations for each problem, one request per generation.

    Args:
        problems: The problems.
        client: The client of the server.
        served_model_name: The model name the vLLM server serves, which is the variant's name.
        decoding: The decoding settings.
        max_output_tokens: The most tokens a generation may have.
        num_generations: The number of generations per problem.
        seed: The seed the per-request seeds are derived from.
        num_workers: The number of requests in flight at once.

    Returns:
        Generations: One row per problem and generation.
    """
    # LiveCodeBench opens its few-shot examples relative to its repo root when the prompts are imported
    with contextlib.chdir(pathlib.Path(lm_styles.__file__).parents[1]):
        from lcb_runner.prompts import code_generation as code_generation_prompts

    # The prompt and the code extraction LiveCodeBench uses for chat models served behind an OpenAI API.
    style = lm_styles.LMStyle.OpenAIChat

    def generate(job: tuple[int, int]) -> dict:
        """Ask the server for one generation for one problem."""
        problem_index, generation_index = job
        problem = problems[problem_index]
        response = client.chat.completions.create(
            model=served_model_name,
            messages=code_generation_prompts.format_prompt_generation(problem, style),
            temperature=decoding.temperature,
            top_p=decoding.top_p,
            presence_penalty=decoding.presence_penalty,
            max_tokens=max_output_tokens,
            seed=seed + problem_index * num_generations + generation_index,
            extra_body={
                "top_k": decoding.top_k,
                "min_p": decoding.min_p,
                "repetition_penalty": decoding.repetition_penalty,
            },
        )
        output = response.choices[0].message.content or ""
        return {
            "question_id": problem.question_id,
            "generation_index": generation_index,
            "output": output,
            "code": extraction_utils.extract_code(output, style),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "finish_reason": response.choices[0].finish_reason,
        }

    # One job for each generation of each problem, run in parallel. A failed request stops the run
    jobs = [
        (problem_index, generation_index)
        for problem_index in range(len(problems))
        for generation_index in range(num_generations)
    ]
    with futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        generations = tqdm.tqdm(
            executor.map(generate, jobs), total=len(jobs), unit="generation"
        )
        return Generations.from_rows(list(generations))
