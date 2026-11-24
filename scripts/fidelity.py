import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import hydra
import pandas as pd
import torch
from hydra.utils import instantiate
from omegaconf import MISSING, OmegaConf
from transformers import AutoModelForImageTextToText, AutoTokenizer, CompressedTensorsConfig, PreTrainedModel

from quantcoder.config import (
    CalibrationDataConfig,
    HfRepoConfig,
    ModelConfig,
    ModelVariantConfig,
    QuantizationConfig,
    store_stage_schema,
)
from quantcoder.hub import download_weights
from quantcoder.model_variants import ModelVariant, WeightSource
from quantcoder.quantization.calibration_data import encode_rows, load_calibration_split
from quantcoder.quantization.fidelity import SequenceComparisons, compare_on_sequence
from quantcoder.runs import open_run, write_json, write_run_record


@dataclass
class FidelityConfig:
    model: ModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    model_variant: ModelVariantConfig = MISSING
    hf_repo: HfRepoConfig = MISSING
    calibration_data: CalibrationDataConfig = MISSING
    num_sequences: int = 256
    max_seq_length: int = 2048
    enable_thinking: bool = False
    # The GPUs of each model. A 27B model in BF16 needs two.
    reference_gpus: list[int] = field(default_factory=lambda: [0])
    candidate_gpus: list[int] = field(default_factory=lambda: [1])
    memory_per_gpu: str = '60GiB'
    output_root: str = 'outputs'


store_stage_schema('fidelity_schema', FidelityConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/fidelity')
def main(config: FidelityConfig) -> None:
    model_variant: ModelVariant = instantiate(config.model_variant)
    if model_variant.is_baseline:
        raise ValueError('The BF16 baseline is the reference: pick a quantized variant')
    run_dir = Path(config.output_root) / 'fidelity' / model_variant.name
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    base = WeightSource(repo_id=config.model.hf_id, revision=config.model.revision)
    reference_dir = download_weights(base)
    candidate_dir = download_weights(model_variant.weight_source(base=base, hf_repo_id=config.hf_repo.repo_id))
    tokenizer = AutoTokenizer.from_pretrained(reference_dir)
    split = load_calibration_split(
        hf_id=config.calibration_data.hf_id,
        revision=config.calibration_data.revision,
        split_seed=config.calibration_data.split_seed,
        heldout_size=config.calibration_data.heldout_size,
    )
    rows = split.heldout.select(range(config.num_sequences))
    sequences = encode_rows(
        rows, tokenizer=tokenizer, max_seq_length=config.max_seq_length, enable_thinking=config.enable_thinking
    )

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='fidelity',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity=model_variant.identity(),
            environment={
                'reference_commit': reference_dir.name,
                'candidate_commit': candidate_dir.name,
                'gpu': torch.cuda.get_device_name(),
            },
        )
        reference = _load(
            weights_dir=reference_dir,
            gpus=config.reference_gpus,
            memory_per_gpu=config.memory_per_gpu,
            decompress=False,
        )
        candidate = _load(
            weights_dir=candidate_dir, gpus=config.candidate_gpus, memory_per_gpu=config.memory_per_gpu, decompress=True
        )

        print(f'Comparing {model_variant.name} with BF16 on {len(sequences)} held-out sequences')
        start = time.perf_counter()
        results = []
        for row_id, input_ids in zip(rows['row_id'], sequences, strict=True):
            fidelity = compare_on_sequence(reference=reference, candidate=candidate, input_ids=input_ids)
            results.append({'row_id': row_id, **fidelity._asdict()})
            if len(results) % 64 == 0:
                print(f'  {len(results)}/{len(sequences)} sequences  {time.perf_counter() - start:.0f}s', flush=True)
        comparisons = SequenceComparisons(pd.DataFrame(results))
        comparisons.save(work_dir / 'sequences.parquet')
        table = comparisons.frame
        num_predictions = table['num_predictions'].sum()
        summary = {
            'kl_divergence': table['kl_divergence'].sum() / num_predictions,
            'top1_agreement': table['top1_agreements'].sum() / num_predictions,
            'reference_perplexity': math.exp(table['reference_nll'].sum() / num_predictions),
            'candidate_perplexity': math.exp(table['candidate_nll'].sum() / num_predictions),
        }
        write_json(work_dir / 'summary.json', {key: float(value) for key, value in summary.items()})

    print(f'KL {summary["kl_divergence"]:.4f} nats/token, top-1 agreement {summary["top1_agreement"]:.3f}')
    print(f'Run directory: {run_dir}')


def _load(*, weights_dir: Path, gpus: list[int], memory_per_gpu: str, decompress: bool) -> PreTrainedModel:
    """Load a model in BF16 spread over the given GPUs only, decompressing a quantized checkpoint to dense weights."""
    model = AutoModelForImageTextToText.from_pretrained(
        weights_dir,
        dtype=torch.bfloat16,
        device_map='auto',
        max_memory={gpu: memory_per_gpu for gpu in gpus},
        **({'quantization_config': CompressedTensorsConfig(run_compressed=False)} if decompress else {}),
    )
    return model.eval()


if __name__ == '__main__':
    main()
