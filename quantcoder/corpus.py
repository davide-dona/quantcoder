import numpy as np
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


def calibration_pool(
    *, hf_id: str, revision: str, split_seed: int, heldout_size: int
) -> Dataset:
    """Load the rows of the corpus that calibration samples are drawn from.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split_seed: The seed of the shuffle that decides which rows are held out.
        heldout_size: The number of rows held out.

    Returns:
        Dataset: Every row that is not held out.
    """
    rows = _load_shuffled(hf_id=hf_id, revision=revision, split_seed=split_seed)
    return rows.select(range(len(rows) - heldout_size))


def heldout_rows(
    *, hf_id: str, revision: str, split_seed: int, heldout_size: int
) -> Dataset:
    """Load the rows of the corpus that are never used for calibration.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split_seed: The seed of the shuffle that decides which rows are held out.
        heldout_size: The number of rows held out.

    Returns:
        Dataset: The held-out rows.
    """
    rows = _load_shuffled(hf_id=hf_id, revision=revision, split_seed=split_seed)
    return rows.select(range(len(rows) - heldout_size, len(rows)))


def _load_shuffled(*, hf_id: str, revision: str, split_seed: int) -> Dataset:
    """Load the corpus of coding problems with solutions, number its rows, and shuffle them.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split_seed: The seed of the shuffle.

    Returns:
        Dataset: Every row with its `corpus_index`, in shuffled order.
    """
    rows = load_dataset(hf_id, revision=revision, split="train")
    missing = {"problem", "solution"} - set(rows.column_names)
    if missing:
        raise ValueError(
            f"{hf_id} has no column {sorted(missing)}, found {rows.column_names}"
        )
    rows = rows.add_column("corpus_index", list(range(len(rows))))
    return rows.select(np.random.default_rng(split_seed).permutation(len(rows)))


def sample_rows(
    pool: Dataset, *, num_samples: int, generator: np.random.Generator
) -> Dataset:
    """Sample a number of rows from the calibration pool, without replacement.

    Args:
        pool: The rows of `calibration_pool`.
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
