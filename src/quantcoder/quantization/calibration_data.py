from typing import NamedTuple

import numpy as np
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


class CalibrationSplit(NamedTuple):
    calibration_pool: Dataset
    heldout: Dataset


def load_and_split(
    *, hf_id: str, revision: str, split_seed: int, heldout_size: int
) -> CalibrationSplit:
    """Load the calibration data, coding problems with solutions, and split it into two disjoint parts.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split_seed: The seed of the shuffle that decides which rows are held out.
        heldout_size: The number of rows held out.

    Returns:
        CalibrationSplit: The calibration pool and the held-out rows.
    """
    # Load the dataset and check it has the expected columns.
    rows = load_dataset(hf_id, revision=revision, split="train")
    missing = {"problem", "solution"} - set(rows.column_names)
    if missing:
        raise ValueError(
            f"{hf_id} has no column {sorted(missing)}, found {rows.column_names}"
        )
    rows = rows.add_column("row_id", list(range(len(rows))))
    # Shuffle the rows and split them into a calibration pool and held-out rows.
    order = np.random.default_rng(split_seed).permutation(len(rows))
    return CalibrationSplit(
        calibration_pool=rows.select(order[:-heldout_size]),
        heldout=rows.select(order[-heldout_size:]),
    )


def sample_rows(
    pool: Dataset, *, num_samples: int, generator: np.random.Generator
) -> Dataset:
    """Sample a number of rows from the calibration pool, without replacement.

    Args:
        pool: The calibration pool of `load_and_split`.
        num_samples: The number of rows sampled.
        generator: The random generator the rows are sampled with.

    Returns:
        Dataset: The sampled rows.
    """
    indices = generator.choice(len(pool), size=num_samples, replace=False)
    return pool.select(np.sort(indices))


def encode_rows(
    rows: Dataset,
    *,
    tokenizer: PreTrainedTokenizerBase,
    max_seq_length: int,
    enable_thinking: bool,
) -> list[list[int]]:
    """Encode the rows of problems and solutions into tokens.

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
            [
                {"role": "user", "content": row["problem"]},
                {"role": "assistant", "content": row["solution"]},
            ],
            tokenize=False,
            enable_thinking=enable_thinking,
        )
        for row in rows
    ]
    return tokenizer(
        texts, add_special_tokens=False, truncation=True, max_length=max_seq_length
    )["input_ids"]
