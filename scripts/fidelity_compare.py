import dataclasses
import pathlib

import hydra
import omegaconf
import torch
import transformers
from hydra.core import config_store

from quantcoder import corpus, model_variants, runs
from quantcoder.benchmarks.fidelity import model_comparison
from quantcoder.hub import checkpoints


@dataclasses.dataclass
class FidelityCompareConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    corpus: corpus.Corpus
    num_sequences: int
    baseline_gpus: list[int] = runs.execution_field()
    variant_gpus: list[int] = runs.execution_field()
    memory_per_gpu: str = runs.execution_field()


config_store.ConfigStore.instance().store(
    name="fidelity_compare_schema", node=FidelityCompareConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/fidelity_compare"
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: FidelityCompareConfig = omegaconf.OmegaConf.to_object(composed_config)
    # Build the model variant from the config
    model_variant = model_variants.ModelVariant.of(
        base_model=config.model, quantization=config.quantization
    )
    if model_variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is what every variant is compared with: pick a quantized variant"
        )
    run = runs.StageRun(stage=runs.Stage.FIDELITY_COMPARE, variant=model_variant)

    # Skip the variant if it was already compared
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
        return

    # Download the baseline and variant weights, and the tokenizer they share
    baseline_dir = checkpoints.download_base_weights(config.model)
    variant_dir = checkpoints.download_variant_weights(
        variant=model_variant, base_model=config.model
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(baseline_dir)
    # Load and encode the held-out sequences of the corpus
    input_ids = corpus.encode_rows(
        config.corpus.heldout_rows().select(range(config.num_sequences)),
        tokenizer=tokenizer,
        max_seq_length=config.corpus.max_seq_length,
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
        # Compare the two models on every sequence, and save the averages
        model_comparison.compare_models(
            baseline=baseline, variant=variant, input_ids=input_ids
        ).save(work_dir)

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
