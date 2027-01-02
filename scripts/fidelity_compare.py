import dataclasses

import hydra
import omegaconf
import transformers
from hydra.core import config_store

from quantcoder import corpus, runs, variants
from quantcoder.benchmarks.fidelity import model_comparison, model_loading
from quantcoder.checkpoints import hub, local


@dataclasses.dataclass
class FidelityCompareConfig(variants.VariantConfig):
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
    variant = config.variant
    if variant.is_baseline:
        raise ValueError(
            "The BF16 baseline is what every variant is compared with: pick a quantized variant"
        )
    run = runs.StageRun(stage=runs.Stage.FIDELITY_COMPARE, variant=variant)

    # Skip the variant if it was already compared
    if run.is_finished(config):
        print(f"Already complete, skipping: {run.dir}")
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

    with run.open(config) as work_dir:
        # Load the baseline and variant models, each on its own GPUs
        baseline_model = model_loading.load_model(
            checkpoint_dir=baseline_dir,
            gpus=config.baseline_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=False,
        )
        variant_model = model_loading.load_model(
            checkpoint_dir=variant_dir,
            gpus=config.variant_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=True,
        )
        print(
            f"Comparing {variant.name} with BF16 on {len(sequences)} held-out sequences"
        )
        # Compare the two models on every sequence, and save the averages
        model_comparison.compare_models(
            baseline=baseline_model, variant=variant_model, sequences=sequences
        ).save(work_dir)


if __name__ == "__main__":
    main()
