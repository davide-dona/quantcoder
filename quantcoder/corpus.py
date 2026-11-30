import numpy as np
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase

from quantcoder.config import CorpusConfig


def calibration_pool(corpus: CorpusConfig) -> Dataset:
    """Load the rows of the corpus that calibration samples are drawn from.

    Args:
        corpus: The corpus, with the seed and size of the held-out split.

    Returns:
        Dataset: Every row that is not held out.
    """
    rows = _load_shuffled(corpus)
    return rows.select(range(len(rows) - corpus.heldout_size))


def heldout_rows(corpus: CorpusConfig) -> Dataset:
    """Load the rows of the corpus that are never used for calibration.

    Args:
        corpus: The corpus, with the seed and size of the held-out split.

    Returns:
        Dataset: The held-out rows.
    """
    rows = _load_shuffled(corpus)
    return rows.select(range(len(rows) - corpus.heldout_size, len(rows)))


def _load_shuffled(corpus: CorpusConfig) -> Dataset:
    """Load the corpus of coding problems with solutions, number its rows, and shuffle them by the split seed."""
    rows = load_dataset(corpus.hf_id, revision=corpus.revision, split="train")
    missing = {"problem", "solution"} - set(rows.column_names)
    if missing:
        raise ValueError(
            f"{corpus.hf_id} has no column {sorted(missing)}, found {rows.column_names}"
        )
    rows = rows.add_column("corpus_index", list(range(len(rows))))
    return rows.select(np.random.default_rng(corpus.split_seed).permutation(len(rows)))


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
) -> list[list[int]]:
    """Encode the rows of problems and solutions into tokens.

    Args:
        rows: Rows with a `problem` and a `solution`.
        tokenizer: The model's tokenizer, whose chat template renders the exchange.
        max_seq_length: The number of tokens each sequence is cut to.

    Returns:
        list[list[int]]: The token ids of each row.
    """
    # Qwen's template writes an empty `<think>\n\n</think>` block before the answer of the last
    # turn, so each text has the form the model sees when served with thinking off.
    texts = [
        tokenizer.apply_chat_template(
            [
                {"role": "user", "content": row["problem"]},
                {"role": "assistant", "content": row["solution"]},
            ],
            tokenize=False,
        )
        for row in rows
    ]
    return tokenizer(
        texts, add_special_tokens=False, truncation=True, max_length=max_seq_length
    )["input_ids"]
