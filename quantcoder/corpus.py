import dataclasses

import datasets
import numpy as np
import transformers


@dataclasses.dataclass
class Corpus:
    """A dataset of coding problems with solutions, split once into calibration and held-out rows.

    Attributes:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split_seed: The seed of the shuffle that decides which rows are held out.
        heldout_size: The number of rows never used for calibration.
        max_seq_length: The number of tokens each encoded row is cut to.
    """

    hf_id: str
    revision: str
    split_seed: int
    heldout_size: int
    max_seq_length: int


def calibration_pool(corpus: Corpus) -> datasets.Dataset:
    """Load the rows of the corpus that calibration samples are drawn from.

    Args:
        corpus: The corpus, with the seed and size of the held-out split.

    Returns:
        Dataset: Every row that is not held out.
    """
    rows = _load_shuffled(corpus)
    return rows.select(range(len(rows) - corpus.heldout_size))


def heldout_rows(corpus: Corpus) -> datasets.Dataset:
    """Load the rows of the corpus that are never used for calibration.

    Args:
        corpus: The corpus, with the seed and size of the held-out split.

    Returns:
        Dataset: The held-out rows.
    """
    rows = _load_shuffled(corpus)
    return rows.select(range(len(rows) - corpus.heldout_size, len(rows)))


def _load_shuffled(corpus: Corpus) -> datasets.Dataset:
    """Load the corpus of coding problems with solutions, number its rows, and shuffle them by the split seed."""
    rows = datasets.load_dataset(corpus.hf_id, revision=corpus.revision, split="train")
    missing = {"problem", "solution"} - set(rows.column_names)
    if missing:
        raise ValueError(
            f"{corpus.hf_id} has no column {sorted(missing)}, found {rows.column_names}"
        )
    rows = rows.add_column("corpus_index", list(range(len(rows))))
    return rows.select(np.random.default_rng(corpus.split_seed).permutation(len(rows)))


def sample_rows(
    pool: datasets.Dataset, *, num_samples: int, generator: np.random.Generator
) -> datasets.Dataset:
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
    rows: datasets.Dataset,
    *,
    tokenizer: transformers.PreTrainedTokenizerBase,
    max_seq_length: int,
) -> list[list[int]]:
    """Encode the rows of problems and solutions into tokens.

    Args:
        rows: Rows with a `problem` and a `solution`.
        tokenizer: The model's tokenizer, whose chat template renders the exchange.
        max_seq_length: The number of tokens each row is cut to.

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
