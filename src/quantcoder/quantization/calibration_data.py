from typing import NamedTuple

import numpy as np
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


class CalibrationSplit(NamedTuple):
    calibration_pool: Dataset
    heldout: Dataset


def load_calibration_split(*, hf_id: str, revision: str, split_seed: int, heldout_size: int) -> CalibrationSplit:
    """Load the calibration data, coding problems with solutions, and split it into two disjoint parts.

    The split depends only on the pinned revision and the split seed, so every run that
    passes the same values sees the same rows on each side. Calibration draws only from
    the pool and the KL divergence reads only the held-out rows, so no model is scored on
    its own calibration text. Each row keeps its position in the source file as `row_id`.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split_seed: The seed of the shuffle that decides which rows are held out.
        heldout_size: The number of rows held out.

    Returns:
        CalibrationSplit: The calibration pool and the held-out rows.
    """
    rows = load_dataset(hf_id, revision=revision, split='train')
    missing = {'problem', 'solution'} - set(rows.column_names)
    if missing:
        raise ValueError(f'{hf_id} has no column {sorted(missing)}, found {rows.column_names}')
    rows = rows.add_column('row_id', list(range(len(rows))))
    order = np.random.default_rng(split_seed).permutation(len(rows))
    return CalibrationSplit(
        calibration_pool=rows.select(order[:-heldout_size]),
        heldout=rows.select(order[-heldout_size:]),
    )


def draw_calibration_rows(pool: Dataset, *, num_samples: int, generator: np.random.Generator) -> Dataset:
    """Draw distinct rows from the calibration pool, in pool order.

    Two runs with the same generator seed draw the same rows, so every method and bit
    width calibrates on the same samples in the same order.

    Args:
        pool: The calibration pool of `load_calibration_split`.
        num_samples: The number of rows drawn.
        generator: The random generator the rows are drawn with.

    Returns:
        Dataset: The drawn rows.
    """
    indices = generator.choice(len(pool), size=num_samples, replace=False)
    return pool.select(np.sort(indices))


def encode_rows(
    rows: Dataset, *, tokenizer: PreTrainedTokenizerBase, max_seq_length: int, enable_thinking: bool
) -> list[list[int]]:
    """Render each row as a chat exchange, the format the instruct models are used in, and tokenize it.

    Args:
        rows: Rows with a `problem` and a `solution`.
        tokenizer: The model's tokenizer, whose chat template renders the exchange.
        max_seq_length: The number of tokens each sequence is cut to.
        enable_thinking: The thinking mode the chat template renders, the same as in serving.

    Returns:
        list[list[int]]: The token ids of each row.
    """
    texts = [
        tokenizer.apply_chat_template(
            [{'role': 'user', 'content': row['problem']}, {'role': 'assistant', 'content': row['solution']}],
            tokenize=False,
            enable_thinking=enable_thinking,
        )
        for row in rows
    ]
    return tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_seq_length)['input_ids']
