import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import hydra
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    CompressedTensorsConfig,
    PreTrainedModel,
)

from quantcoder.benchmarks.fidelity.comparison import compare_models
from quantcoder.benchmarks.fidelity.sequence_comparisons import SequenceComparisons
from quantcoder.config import (
    CorpusConfig,
    HfRepoConfig,
    ModelConfig,
    QuantizationConfig,
)
from quantcoder.corpus import encode_rows, heldout_rows
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.runs import open_run, write_run_record


@dataclass
class FidelityConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    corpus: CorpusConfig = MISSING
    num_sequences: int = 256
    max_seq_length: int = 2048
    enable_thinking: bool = False
    # The GPUs of each model. A 27B model in BF16 needs two.
    reference_gpus: list[int] = field(default_factory=lambda: [0])
    candidate_gpus: list[int] = field(default_factory=lambda: [1])
    memory_per_gpu: str = "60GiB"
    output_root: str = "outputs"


ConfigStore.instance().store(name="fidelity_schema", node=FidelityConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/fidelity")
def main(config: FidelityConfig) -> None:
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    if model_variant.is_baseline:
        raise ValueError("The BF16 baseline is the reference: pick a quantized variant")

    # Check if the run directory already exists, to avoid re-running the same comparison
    run_dir = Path(config.output_root) / "fidelity" / model_variant.name
    if run_dir.exists():
        print(f"Already complete, skipping: {run_dir}")
        return

    # Download the reference and candidate weights, with their tokenizer.
    base = WeightSource(repo_id=config.model.hf_id, revision=config.model.revision)
    reference_dir = download_weights(base)
    candidate_dir = download_weights(
        model_variant.weight_source(base=base, hf_repo_id=config.hf_repo.repo_id)
    )
    tokenizer = AutoTokenizer.from_pretrained(reference_dir)

    # Load and encode the held-out sequences from the corpus
    rows = heldout_rows(
        hf_id=config.corpus.hf_id,
        revision=config.corpus.revision,
        split_seed=config.corpus.split_seed,
        heldout_size=config.corpus.heldout_size,
    ).select(range(config.num_sequences))
    input_ids = encode_rows(
        rows,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
        enable_thinking=config.enable_thinking,
    )

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage="fidelity",
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={
                "reference_commit": reference_dir.name,
                "candidate_commit": candidate_dir.name,
                "gpu": torch.cuda.get_device_name(),
            },
        )
        # Load the reference and candidate models, on their respective GPUs.
        reference = _load(
            weights_dir=reference_dir,
            gpus=config.reference_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=False,
        )
        candidate = _load(
            weights_dir=candidate_dir,
            gpus=config.candidate_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=True,
        )

        print(
            f"Comparing {model_variant.name} with BF16 on {len(input_ids)} held-out sequences"
        )
        # Compare the two models on every sequence, one at a time, and save the results to disk
        comparisons = compare_models(
            reference=reference,
            candidate=candidate,
            corpus_indices=list(rows["corpus_index"]),
            input_ids=input_ids,
            on_sequence=_progress(total=len(input_ids), every=64),
        )
        comparisons.save(work_dir / SequenceComparisons.FILE_NAME)

    print(f"Run directory: {run_dir}")


def _progress(*, total: int, every: int) -> Callable[[], None]:
    """Return a callback that prints progress every `every` sequences."""
    start = time.perf_counter()
    done = 0

    def on_sequence() -> None:
        nonlocal done
        done += 1
        if done % every == 0 or done == total:
            print(
                f"  {done}/{total} sequences  {time.perf_counter() - start:.0f}s",
                flush=True,
            )

    return on_sequence


def _load(
    *, weights_dir: Path, gpus: list[int], memory_per_gpu: str, decompress: bool
) -> PreTrainedModel:
    """Load a model in BF16 spread over the given GPUs only, decompressing a quantized checkpoint to dense weights."""
    model = AutoModelForImageTextToText.from_pretrained(
        weights_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory={gpu: memory_per_gpu for gpu in gpus},
        **(
            {"quantization_config": CompressedTensorsConfig(run_compressed=False)}
            if decompress
            else {}
        ),
    )
    return model.eval()


if __name__ == "__main__":
    main()
