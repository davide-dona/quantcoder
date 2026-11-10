import math
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from quantcoder.corpus import encode_rows, load_corpus_split
from quantcoder.fidelity import compare_on_sequence
from quantcoder.models import download_weights, load_model
from quantcoder.runs import open_run, read_identity, write_json, write_jsonl, write_run_record


@hydra.main(version_base=None, config_path='../configs', config_name='fidelity')
def main(config: DictConfig) -> None:
    quantization_run = Path(config.quantization_run)
    identity = read_identity(quantization_run)
    if identity['model'] != config.model.name:
        raise ValueError(f'{quantization_run} quantizes {identity["model"]}, not {config.model.name}')
    calibration_corpus = OmegaConf.load(quantization_run / 'config.yaml').corpus
    if calibration_corpus != config.corpus:
        raise ValueError(
            f'{quantization_run} split its corpus as {OmegaConf.to_container(calibration_corpus)}, which differs '
            'from the corpus configured here, so the held-out rows may overlap its calibration rows'
        )

    run_dir = Path(config.output_root) / 'fidelity' / identity['model'] / identity['variant'] / config.run_id
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir, stage='fidelity', resolved_config=OmegaConf.to_yaml(config, resolve=True), identity=identity
        )
        tokenizer = AutoTokenizer.from_pretrained(config.model.hf_id, revision=config.model.revision)
        dtype = getattr(torch, config.torch_dtype)
        reference = load_model(
            weights_dir=download_weights(hf_id=config.model.hf_id, revision=config.model.revision),
            dtype=dtype,
            device=config.device,
        )
        candidate = load_model(weights_dir=quantization_run / 'checkpoint', dtype=dtype, device=config.device)

        split = load_corpus_split(
            hf_id=config.corpus.hf_id,
            revision=config.corpus.revision,
            split_seed=config.corpus.split_seed,
            heldout_size=config.corpus.heldout_size,
        )
        rows = split.heldout.select(range(config.num_sequences))
        sequences = encode_rows(rows, tokenizer=tokenizer, max_seq_length=config.max_seq_length)

        print(f'Comparing {identity["model"]} {identity["variant"]} with bf16 on {len(sequences)} held-out sequences')
        start = time.perf_counter()
        results = []
        for row_id, input_ids in zip(rows['row_id'], sequences):
            fidelity = compare_on_sequence(reference=reference, candidate=candidate, input_ids=input_ids)
            results.append({'row_id': row_id, **fidelity._asdict()})
            if len(results) % 64 == 0:
                print(f'  {len(results)}/{len(sequences)} sequences  {time.perf_counter() - start:.0f}s')

        num_predictions = sum(result['num_predictions'] for result in results)
        summary = {
            'num_sequences': len(results),
            'num_predictions': num_predictions,
            'reference_perplexity': math.exp(sum(result['reference_nll'] for result in results) / num_predictions),
            'candidate_perplexity': math.exp(sum(result['candidate_nll'] for result in results) / num_predictions),
            'kl_divergence': sum(result['kl_divergence'] for result in results) / num_predictions,
            'top1_agreement': sum(result['top1_agreements'] for result in results) / num_predictions,
        }
        write_jsonl(work_dir / 'sequences.jsonl', results)
        write_json(work_dir / 'summary.json', summary)

    print(
        f'perplexity {summary["candidate_perplexity"]:.3f} (bf16 {summary["reference_perplexity"]:.3f})  '
        f'KL {summary["kl_divergence"]:.4f} nats/token  top-1 agreement {summary["top1_agreement"]:.3f}'
    )
    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
