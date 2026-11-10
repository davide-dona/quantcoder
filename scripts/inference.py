import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer

from quantcoder.benchmarks import load_problems
from quantcoder.generation import build_prompt, generate_completions
from quantcoder.models import download_weights, load_model, weight_bytes
from quantcoder.runs import open_run, read_identity, write_json, write_jsonl, write_run_record


@hydra.main(version_base=None, config_path='../configs', config_name='inference')
def main(config: DictConfig) -> None:
    if config.quantization_run is None:
        variant = {'model': config.model.name, 'variant': 'bf16', 'method': 'none', 'num_bits': 16}
        weights_dir = download_weights(hf_id=config.model.hf_id, revision=config.model.revision)
    else:
        variant = read_identity(Path(config.quantization_run))
        if variant['model'] != config.model.name:
            raise ValueError(f'{config.quantization_run} quantizes {variant["model"]}, not {config.model.name}')
        weights_dir = Path(config.quantization_run) / 'checkpoint'

    run_dir = (
        Path(config.output_root)
        / 'inference'
        / config.benchmark
        / config.model.name
        / variant['variant']
        / config.run_id
    )
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='inference',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity={**variant, 'benchmark': config.benchmark},
        )
        problems = load_problems(benchmark=config.benchmark)
        tokenizer = AutoTokenizer.from_pretrained(config.model.hf_id, revision=config.model.revision)
        model = load_model(weights_dir=weights_dir, dtype=getattr(torch, config.torch_dtype), device=config.device)

        task_ids = list(problems)[: config.limit]
        prompts = [
            build_prompt(
                task_prompt=problems[task_id]['prompt'],
                tokenizer=tokenizer,
                instruction_prefix=config.prompt.instruction_prefix,
                response_prefix=config.prompt.response_prefix,
            )
            for task_id in task_ids
        ]

        print(f'Generating {len(prompts)} {config.benchmark} solutions with {config.model.name} {variant["variant"]}')
        start = time.perf_counter()
        completions = generate_completions(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            max_new_tokens=config.max_new_tokens,
            batch_size=config.batch_size,
            stop_strings=list(config.prompt.stop_strings),
            on_progress=lambda done: print(f'  {done}/{len(prompts)} tasks  {time.perf_counter() - start:.0f}s'),
        )

        write_jsonl(
            work_dir / 'samples.jsonl',
            (
                {'task_id': task_id, 'prompt': prompt, 'completion': completion}
                for task_id, prompt, completion in zip(task_ids, prompts, completions)
            ),
        )
        write_json(
            work_dir / 'summary.json',
            {
                'num_tasks': len(task_ids),
                'weight_bytes': weight_bytes(weights_dir),
                'generation_seconds': time.perf_counter() - start,
            },
        )

    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
