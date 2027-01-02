import dataclasses

import hydra
import omegaconf
import torch
import transformers
from hydra.core import config_store

from quantcoder import corpus, model_variants, runs, weights
from quantcoder.benchmarks.fidelity import model_comparison, model_loading
from quantcoder.hub import checkpoints


@dataclasses.dataclass
class FidelityCompareConfig:
    model: model_variants.BaseModel
    quantization: model_variants.Quantization
    local_weights: bool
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
    model_variant = model_variants.ModelVariant(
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

    # Get the baseline and variant weights, and the tokenizer they share
    baseline_dir = checkpoints.download_base_weights(config.model)
    variant_weights = weights.VariantWeights.of(
        variant=model_variant, local=config.local_weights
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(baseline_dir)
    # Load and encode the held-out sequences of the corpus
    sequences = corpus.encode_rows(
        config.corpus.heldout_rows().select(range(config.num_sequences)),
        tokenizer=tokenizer,
        max_seq_length=config.corpus.max_seq_length,
    )

    with run.open(
        config=config,
        environment={
            "baseline_commit": baseline_dir.name,
            "variant_version": variant_weights.version,
            "gpu": torch.cuda.get_device_name(),
        },
    ) as work_dir:
        # Load the baseline and variant models, each on its own GPUs
        baseline = model_loading.load_model(
            weights_dir=baseline_dir,
            gpus=config.baseline_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=False,
        )
        variant = model_loading.load_model(
            weights_dir=variant_weights.dir,
            gpus=config.variant_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=True,
        )
        print(
            f"Comparing {model_variant.name} with BF16 on {len(sequences)} held-out sequences"
        )
        # Compare the two models on every sequence, and save the averages
        model_comparison.compare_models(
            baseline=baseline, variant=variant, sequences=sequences
        ).save(work_dir)


if __name__ == "__main__":
    main()
