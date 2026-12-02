import dataclasses
import pathlib

import hydra
import omegaconf
import torch
import transformers
from hydra.core import config_store

from quantcoder import config_schemas, corpus, hub, model_variants, progress
from quantcoder.benchmarks.fidelity import fidelity_metrics, sequence_measures
from quantcoder.runs import pipeline


@dataclasses.dataclass
class FidelityCompareConfig:
    model: config_schemas.ModelConfig = omegaconf.MISSING
    quantization: config_schemas.QuantizationConfig = omegaconf.MISSING
    hf_repo: config_schemas.HfRepoConfig = omegaconf.MISSING
    corpus: config_schemas.CorpusConfig = omegaconf.MISSING
    num_sequences: int = omegaconf.MISSING
    max_seq_length: int = omegaconf.MISSING
    baseline_gpus: list[int] = omegaconf.MISSING
    variant_gpus: list[int] = omegaconf.MISSING
    memory_per_gpu: str = omegaconf.MISSING
    output_root: str = omegaconf.MISSING


config_store.ConfigStore.instance().store(
    name="fidelity_compare_schema", node=FidelityCompareConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/fidelity_compare"
)
def main(config: FidelityCompareConfig) -> None:
    config_schemas.check_complete(config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.from_config(
        config.model, config.quantization
    )
    if model_variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is what every variant is compared with: pick a quantized variant"
        )
    run = pipeline.FIDELITY_COMPARE.run_of(
        output_root=config.output_root, variant=model_variant
    )

    # Compare the variant with BF16, unless an earlier run already did
    if not run.is_finished:
        # Download the baseline and variant weights, and the tokenizer they share
        base = model_variants.WeightSource.from_config(config.model)
        baseline_dir = hub.download_weights(base)
        variant_dir = hub.download_weights(
            model_variant.weight_source(base=base, hf_repo_id=config.hf_repo.repo_id)
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(baseline_dir)
        # Load and encode the held-out sequences of the corpus
        rows = corpus.heldout_rows(config.corpus).select(range(config.num_sequences))
        input_ids = corpus.encode_rows(
            rows,
            tokenizer=tokenizer,
            max_seq_length=config.max_seq_length,
        )

        with run.open(
            config=config,
            environment={
                "baseline_commit": baseline_dir.name,
                "variant_commit": variant_dir.name,
                "gpu": torch.cuda.get_device_name(),
            },
        ) as work_dir:
            # Load the baseline and variant models, each on its own GPUs
            baseline = _load(
                weights_dir=baseline_dir,
                gpus=config.baseline_gpus,
                memory_per_gpu=config.memory_per_gpu,
                decompress=False,
            )
            variant = _load(
                weights_dir=variant_dir,
                gpus=config.variant_gpus,
                memory_per_gpu=config.memory_per_gpu,
                decompress=True,
            )
            print(
                f"Comparing {model_variant.name} with BF16 on {len(input_ids)} held-out sequences"
            )
            # Compare the two models on every sequence, one at a time, and save the sums of each
            sequences = sequence_measures.compare_sequences(
                baseline=baseline,
                variant=variant,
                corpus_indices=list(rows["corpus_index"]),
                input_ids=input_ids,
                on_sequence=progress.progress_printer(
                    total=len(input_ids), every=64, noun="sequences"
                ),
            )
            sequences.save(work_dir / sequence_measures.SequenceMeasures.FILE_NAME)

    # Compute the variant's metrics from the sums of every sequence, again on every run
    run.save_derived(
        fidelity_metrics.FidelityMetrics.of(
            sequence_measures.SequenceMeasures.load(
                run.dir / sequence_measures.SequenceMeasures.FILE_NAME
            )
        )
    )
    print(f"Run directory: {run.dir}")


def _load(
    *, weights_dir: pathlib.Path, gpus: list[int], memory_per_gpu: str, decompress: bool
) -> transformers.PreTrainedModel:
    """Load a model in BF16 spread over the given GPUs only.

    Args:
        weights_dir: The checkpoint, either the official BF16 one or a quantized one in the
            compressed-tensors format.
        gpus: The indices of the GPUs the model is spread over.
        memory_per_gpu: The most memory the weights take on each GPU, such as `60GiB`.
        decompress: Whether to turn the quantized weights back into dense BF16 ones, so the
            model runs the same BF16 kernels as the baseline.

    Returns:
        PreTrainedModel: The model, in evaluation mode.
    """
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        weights_dir,
        dtype=torch.bfloat16,
        device_map="auto",
        max_memory=dict.fromkeys(gpus, memory_per_gpu),
        **(
            {
                "quantization_config": transformers.CompressedTensorsConfig(
                    run_compressed=False
                )
            }
            if decompress
            else {}
        ),
    )
    return model.eval()


if __name__ == "__main__":
    main()
