import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf
from transformers import (
    AutoModelForImageTextToText,
    AutoTokenizer,
    CompressedTensorsConfig,
    PreTrainedModel,
)

from quantcoder.benchmarks.fidelity.comparison import compare_on_sequence
from quantcoder.benchmarks.fidelity.sequences import SequenceComparisons
from quantcoder.config import (
    CalibrationDataConfig,
    HfRepoConfig,
    ModelConfig,
    QuantizationConfig,
)
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.quantization.calibration_data import encode_rows, load_and_split
from quantcoder.runs import open_run, write_json, write_run_record


@dataclass
class FidelityConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    calibration_data: CalibrationDataConfig = MISSING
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
    model_variant = ModelVariant.from_config(config.model, config.quantization)
    if model_variant.is_baseline:
        raise ValueError("The BF16 baseline is the reference: pick a quantized variant")
    run_dir = Path(config.output_root) / "fidelity" / model_variant.name
    if run_dir.exists():
        print(f"Already complete, skipping: {run_dir}")
        return

    base = WeightSource(repo_id=config.model.hf_id, revision=config.model.revision)
    reference_dir = download_weights(base)
    candidate_dir = download_weights(
        model_variant.weight_source(base=base, hf_repo_id=config.hf_repo.repo_id)
    )
    tokenizer = AutoTokenizer.from_pretrained(reference_dir)
    split = load_and_split(
        hf_id=config.calibration_data.hf_id,
        revision=config.calibration_data.revision,
        split_seed=config.calibration_data.split_seed,
        heldout_size=config.calibration_data.heldout_size,
    )
    rows = split.heldout.select(range(config.num_sequences))
    sequences = encode_rows(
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
            f"Comparing {model_variant.name} with BF16 on {len(sequences)} held-out sequences"
        )
        start = time.perf_counter()
        results = []
        for row_id, input_ids in zip(rows["row_id"], sequences, strict=True):
            sums = compare_on_sequence(
                reference=reference, candidate=candidate, input_ids=input_ids
            )
            results.append({"row_id": row_id, **sums._asdict()})
            if len(results) % 64 == 0:
                print(
                    f"  {len(results)}/{len(sequences)} sequences  {time.perf_counter() - start:.0f}s",
                    flush=True,
                )
        comparisons = SequenceComparisons(pd.DataFrame(results))
        comparisons.save(work_dir / SequenceComparisons.FILE_NAME)
        fidelity = comparisons.fidelity()
        write_json(work_dir / "summary.json", asdict(fidelity))

    print(
        f"KL {fidelity.kl_divergence:.4f} nats/token, top-1 agreement {fidelity.top1_agreement:.3f}"
    )
    print(f"Run directory: {run_dir}")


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
