from collections.abc import Callable

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

_SPLIT_MARKER = '<<completion starts here>>'


def build_prompt(
    *, task_prompt: str, tokenizer: PreTrainedTokenizerBase, instruction_prefix: str, response_prefix: str
) -> str:
    """Render a benchmark task as a chat whose assistant turn stops right after opening a Python code block.

    The model then continues with code only, which is the protocol EvalPlus uses for chat models.
    """
    request = f'{instruction_prefix}\n```\n{task_prompt.strip()}\n```\n'
    response = f'{response_prefix}\n```python\n{_SPLIT_MARKER}\n```\n'
    chat = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': request}, {'role': 'assistant', 'content': response}], tokenize=False
    )
    return chat.split(_SPLIT_MARKER)[0]


@torch.inference_mode()
def generate_completions(
    *,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int,
    stop_strings: list[str],
    on_progress: Callable[[int], None],
) -> list[str]:
    """Greedily continue each prompt and cut the continuation at the first stop string.

    Prompts are batched by length to limit padding. `on_progress` receives the number
    of prompts finished so far after every batch.
    """
    longest_first = sorted(range(len(prompts)), key=lambda index: len(prompts[index]), reverse=True)
    completions = [''] * len(prompts)
    for start in range(0, len(prompts), batch_size):
        batch = longest_first[start : start + batch_size]
        inputs = tokenizer(
            [prompts[index] for index in batch],
            return_tensors='pt',
            padding=True,
            padding_side='left',
            add_special_tokens=False,
        ).to(model.device)
        outputs = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False, stop_strings=stop_strings, tokenizer=tokenizer
        )
        texts = tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1] :], skip_special_tokens=True)
        for index, text in zip(batch, texts):
            completions[index] = _cut_at_first_stop(text, stop_strings=stop_strings)
        on_progress(start + len(batch))
    return completions


def _cut_at_first_stop(text: str, *, stop_strings: list[str]) -> str:
    positions = [text.find(stop) for stop in stop_strings if stop in text]
    return text[: min(positions)] if positions else text
