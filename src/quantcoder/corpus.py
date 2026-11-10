from typing import NamedTuple

import numpy as np
from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


class CorpusSplit(NamedTuple):
    calibration_pool: Dataset
    heldout: Dataset


def load_corpus_split(*, hf_id: str, revision: str, split_seed: int, heldout_size: int) -> CorpusSplit:
    """Load a corpus of coding problems with solutions and split it into two disjoint parts.

    The split depends only on the pinned revision and the split seed, so every run that
    passes the same values sees the same rows on each side. Each row keeps its position
    in the source file as `row_id`.
    """
    rows = load_dataset(hf_id, revision=revision, split='train')
    missing = {'problem', 'solution'} - set(rows.column_names)
    if missing:
        raise ValueError(f'{hf_id} has no column {sorted(missing)}, found {rows.column_names}')
    rows = rows.add_column('row_id', list(range(len(rows))))
    order = np.random.default_rng(split_seed).permutation(len(rows))
    return CorpusSplit(
        calibration_pool=rows.select(order[:-heldout_size]),
        heldout=rows.select(order[-heldout_size:]),
    )


def draw_calibration_rows(pool: Dataset, *, num_samples: int, generator: np.random.Generator) -> Dataset:
    """Draw distinct rows from the calibration pool, in pool order."""
    indices = generator.choice(len(pool), size=num_samples, replace=False)
    return pool.select(np.sort(indices))


def encode_rows(rows: Dataset, *, tokenizer: PreTrainedTokenizerBase, max_seq_length: int) -> list[list[int]]:
    """Render each row as a chat exchange, the format the instruct models are used in, and tokenize it."""
    texts = [
        tokenizer.apply_chat_template(
            [{'role': 'user', 'content': row['problem']}, {'role': 'assistant', 'content': row['solution']}],
            tokenize=False,
        )
        for row in rows
    ]
    return tokenizer(texts, add_special_tokens=False, truncation=True, max_length=max_seq_length)['input_ids']
