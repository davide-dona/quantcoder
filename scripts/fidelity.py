from dataclasses import dataclass
from pathlib import Path

import hydra
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    CompressedTensorsConfig,
    PreTrainedModel,
)

from quantcoder.benchmarks.fidelity.metrics import FidelityMetrics
from quantcoder.benchmarks.fidelity.sequence_comparisons import (
    SequenceComparisons,
    compare_models,
)
from quantcoder.config import (
    CorpusConfig,
    HfRepoConfig,
    ModelConfig,
    QuantizationConfig,
    check_complete,
)
from quantcoder.corpus import encode_rows, heldout_rows
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.progress import progress_printer
from quantcoder.runs.pipeline import FIDELITY


@dataclass
class FidelityConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    corpus: CorpusConfig = MISSING
    num_sequences: int = MISSING
    max_seq_length: int = MISSING
    reference_gpus: list[int] = MISSING
    candidate_gpus: list[int] = MISSING
    memory_per_gpu: str = MISSING
    output_root: str = MISSING


ConfigStore.instance().store(name="fidelity_schema", node=FidelityConfig)


@hydra.main(version_base=None, config_path="../configs", config_name="stages/fidelity")
def main(config: FidelityConfig) -> None:
    check_complete(config)
    # Build the model variant from the config
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    if model_variant.is_baseline:
        raise ValueError("The BF16 baseline is the reference: pick a quantized variant")
    run = FIDELITY.run_of(output_root=config.output_root, variant=model_variant)

    # Compare the variant with BF16, unless an earlier run already did
    if not run.is_finished:
        # Download the reference and candidate weights, and the tokenizer they share
        base = WeightSource.from_config(config.model)
        reference_dir = download_weights(base)
        candidate_dir = download_weights(
            model_variant.weight_source(base=base, hf_repo_id=config.hf_repo.repo_id)
        )
        tokenizer = AutoTokenizer.from_pretrained(reference_dir)
        # Load and encode the held-out sequences of the corpus
        rows = heldout_rows(config.corpus).select(range(config.num_sequences))
        input_ids = encode_rows(
            rows,
            tokenizer=tokenizer,
            max_seq_length=config.max_seq_length,
        )

        with run.open(
            config=config,
            environment={
                "reference_commit": reference_dir.name,
                "candidate_commit": candidate_dir.name,
                "gpu": torch.cuda.get_device_name(),
            },
        ) as work_dir:
            # Load the reference and candidate models, each on its own GPUs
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
            # Compare the two models on every sequence, one at a time, and save the sums
            comparisons = compare_models(
                reference=reference,
                candidate=candidate,
                corpus_indices=list(rows["corpus_index"]),
                input_ids=input_ids,
                on_sequence=progress_printer(
                    total=len(input_ids), every=64, noun="sequences"
                ),
            )
            comparisons.save(work_dir / SequenceComparisons.FILE_NAME)

    # Compute the variant's metrics from the sums of every sequence, again on every run
    run.save_derived(
        FidelityMetrics.of(
            SequenceComparisons.load(run.dir / SequenceComparisons.FILE_NAME)
        )
    )
    print(f"Run directory: {run.dir}")


def _load(
    *, weights_dir: Path, gpus: list[int], memory_per_gpu: str, decompress: bool
) -> PreTrainedModel:
    """Load a model in BF16 spread over the given GPUs only.

    Args:
        weights_dir: The checkpoint, either the official BF16 one or a quantized one in the
            compressed-tensors format.
        gpus: The indices of the GPUs the model is spread over.
        memory_per_gpu: The most memory the weights take on each GPU, such as `60GiB`.
        decompress: Whether to turn the quantized weights back into dense BF16 ones, so the
            model runs the same BF16 kernels as the reference.

    Returns:
        PreTrainedModel: The model, in evaluation mode.
    """
    model = AutoModelForImageTextToText.from_pretrained(
        weights_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=dict.fromkeys(gpus, memory_per_gpu),
        **(
            {"quantization_config": CompressedTensorsConfig(run_compressed=False)}
            if decompress
            else {}
        ),
    )
    return model.eval()


if __name__ == "__main__":
    main()
