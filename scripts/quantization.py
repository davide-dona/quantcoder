import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
from datasets import Dataset
from hydra.utils import instantiate
from llmcompressor import oneshot
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from quantcoder.corpus import draw_calibration_rows, encode_rows, load_corpus_split
from quantcoder.models import download_weights, load_model, weight_bytes
from quantcoder.runs import open_run, write_json, write_run_record


@hydra.main(version_base=None, config_path='../configs', config_name='quantization')
def main(config: DictConfig) -> None:
    run_dir = Path(config.output_root) / 'quantization' / config.model.name / config.variant / config.run_id
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return
    logger.remove()
    logger.add(sys.stderr, filter=lambda record: record['level'].name in ('ERROR', 'CRITICAL'))

    torch.manual_seed(config.seed)
    (calibration_seed,) = np.random.SeedSequence(config.seed).generate_state(1)
    calibration_generator = np.random.default_rng(calibration_seed)

    recipe = instantiate(config.method.recipe, _convert_='all')
    tokenizer = AutoTokenizer.from_pretrained(config.model.hf_id, revision=config.model.revision)

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='quantization',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity={
                'model': config.model.name,
                'variant': config.variant,
                'method': config.method.name,
                'num_bits': config.num_bits,
            },
        )
        print(f'Quantizing {config.model.name} to {config.variant}')
        model = load_model(
            weights_dir=download_weights(hf_id=config.model.hf_id, revision=config.model.revision),
            dtype=getattr(torch, config.torch_dtype),
            device='cpu',
        )

        calibration_rows = None
        calibration_set = None
        if any(modifier.requires_calibration_data for modifier in recipe):
            split = load_corpus_split(
                hf_id=config.corpus.hf_id,
                revision=config.corpus.revision,
                split_seed=config.corpus.split_seed,
                heldout_size=config.corpus.heldout_size,
            )
            calibration_rows = draw_calibration_rows(
                split.calibration_pool, num_samples=config.calibration.num_samples, generator=calibration_generator
            )
            input_ids = encode_rows(
                calibration_rows, tokenizer=tokenizer, max_seq_length=config.calibration.max_seq_length
            )
            calibration_set = Dataset.from_dict({'input_ids': input_ids})

        start = time.perf_counter()
        oneshot(
            model=model,
            recipe=recipe,
            dataset=calibration_set,
            num_calibration_samples=config.calibration.num_samples,
            max_seq_length=config.calibration.max_seq_length,
            shuffle_calibration_samples=False,
        )
        seconds = time.perf_counter() - start

        checkpoint_dir = work_dir / 'checkpoint'
        model.save_pretrained(checkpoint_dir, save_compressed=True)
        checkpoint_bytes = weight_bytes(checkpoint_dir)
        write_json(
            work_dir / 'summary.json',
            {
                'checkpoint_bytes': checkpoint_bytes,
                'quantization_seconds': seconds,
                'calibration_row_ids': None if calibration_rows is None else list(calibration_rows['row_id']),
            },
        )

    print(f'Quantized in {seconds:.0f}s, checkpoint {checkpoint_bytes / 1e9:.2f} GB')
    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
