import dataclasses

import hydra
import omegaconf
import transformers
from hydra.core import config_store

from quantcoder import corpus, outputs, variants
from quantcoder.benchmarks.fidelity import comparison, loading
from quantcoder.checkpoints import hub, local


@dataclasses.dataclass
class FidelityCompareConfig(variants.VariantConfig):
    local_weights: bool
    corpus: corpus.Corpus
    num_sequences: int
    baseline_gpus: list[int]
    variant_gpus: list[int]
    memory_per_gpu: str


config_store.ConfigStore.instance().store(
    name="fidelity_compare_schema", node=FidelityCompareConfig
)


@hydra.main(
    version_base=None, config_path="../configs", config_name="stages/fidelity_compare"
)
def main(composed_config: omegaconf.DictConfig) -> None:
    config: FidelityCompareConfig = omegaconf.OmegaConf.to_object(composed_config)
    variant = config.variant
    if variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is what every variant is compared with: pick a quantized variant"
        )
    writer = outputs.OutputWriter(stage=outputs.Stage.FIDELITY_COMPARE, config=config)

    # Skip the variant if it was already compared
    if writer.is_already_saved():
        print(
            f"Already saved, skipping: {writer.dir} (move it away to run the stage again)"
        )
        return

    # Get the baseline and variant checkpoints, and the tokenizer they share
    baseline_dir = hub.download_base_model(config.model)
    variant_dir = (
        local.variant_checkpoint_dir(variant)
        if config.local_weights
        else hub.download_variant(variant)
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(baseline_dir)
    # Load and encode the held-out sequences of the corpus
    sequences = corpus.encode_rows(
        config.corpus.heldout_rows().select(range(config.num_sequences)),
        tokenizer=tokenizer,
        max_seq_length=config.corpus.max_seq_length,
    )

    with writer.draft() as draft_dir:
        # Load the baseline and variant models, each on its own GPUs
        baseline_model = loading.load_model(
            checkpoint_dir=baseline_dir,
            gpus=config.baseline_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=False,
        )
        variant_model = loading.load_model(
            checkpoint_dir=variant_dir,
            gpus=config.variant_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=True,
        )
        print(
            f"Comparing {variant.name} with BF16 on {len(sequences)} held-out sequences"
        )
        # Compare the two models on every sequence, and save the averages
        comparison.compare_models(
            baseline=baseline_model, variant=variant_model, sequences=sequences
        ).save(draft_dir)


if __name__ == "__main__":
    main()
