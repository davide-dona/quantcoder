import threading
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import hydra
from huggingface_hub import snapshot_download
from hydra.utils import instantiate
from omegaconf import MISSING, OmegaConf
from openai import OpenAI

from quantcoder.config import (
    BaseModelConfig,
    LiveCodeBenchReleaseConfig,
    QuantizationConfig,
    ServingConfig,
    VariantConfig,
    store_stage_schema,
)
from quantcoder.livecodebench import DecodingSettings, grade_answers, load_problems, sample_answers
from quantcoder.runs import open_run, write_json, write_run_record
from quantcoder.serving import ServerSettings
from quantcoder.variants import Variant


@dataclass
class RunLiveCodeBenchConfig:
    base_model: BaseModelConfig = MISSING
    quantization: QuantizationConfig = MISSING
    variant: VariantConfig = MISSING
    serving: ServingConfig = MISSING
    livecodebench_release: LiveCodeBenchReleaseConfig = MISSING
    num_samples: int = 10
    max_tokens: int = 8192
    seed: int = 0
    num_workers: int = 64
    num_test_processes: int = 16
    test_timeout_s: int = 6
    request_timeout_s: float = 1800
    output_root: str = 'outputs'


store_stage_schema('livecodebench_schema', RunLiveCodeBenchConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/livecodebench')
def main(config: RunLiveCodeBenchConfig) -> None:
    variant: Variant = instantiate(config.variant)
    settings: ServerSettings = instantiate(config.serving.vllm)
    run_dir = Path(config.output_root) / 'livecodebench' / variant.name / config.serving.decoding.name
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    dataset_dir = Path(
        snapshot_download(
            config.livecodebench_release.hf_id,
            repo_type='dataset',
            revision=config.livecodebench_release.revision,
            allow_patterns='*.jsonl',
        )
    )
    problems = load_problems(dataset_dir=dataset_dir, release_version=config.livecodebench_release.release_version)
    decoding = DecodingSettings(
        temperature=config.serving.decoding.temperature,
        top_p=config.serving.decoding.top_p,
        top_k=config.serving.decoding.top_k,
        min_p=config.serving.decoding.min_p,
        presence_penalty=config.serving.decoding.presence_penalty,
        repetition_penalty=config.serving.decoding.repetition_penalty,
        max_tokens=config.max_tokens,
    )
    client = OpenAI(base_url=settings.base_url, api_key='EMPTY', timeout=config.request_timeout_s, max_retries=5)

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='livecodebench',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity={**variant.identity(), 'decoding': config.serving.decoding.name},
            environment={'livecodebench_version': version('livecodebench')},
        )
        total = len(problems) * config.num_samples
        print(
            f'{variant.name}: {len(problems)} problems x {config.num_samples} samples ({config.serving.decoding.name})'
        )
        start = time.perf_counter()
        answers = sample_answers(
            problems=problems,
            client=client,
            model=variant.name,
            decoding=decoding,
            num_samples=config.num_samples,
            seed=config.seed,
            num_workers=config.num_workers,
            on_answer=_progress(total=total, every=500, start=start),
        )
        answering_seconds = time.perf_counter() - start
        generations = grade_answers(
            problems=problems,
            answers=answers,
            num_processes=config.num_test_processes,
            timeout_s=config.test_timeout_s,
        )
        generations.save(work_dir / 'generations.parquet')
        write_json(
            work_dir / 'summary.json',
            {'answering_seconds': answering_seconds, 'pass_rate': float(generations.frame['passed'].mean())},
        )

    print(f'Share of passing answers: {generations.frame["passed"].mean():.3f}')
    print(f'Run directory: {run_dir}')


def _progress(*, total: int, every: int, start: float):
    """Return a thread-safe callback that prints progress every `every` answers."""
    lock = threading.Lock()
    done = 0

    def on_answer() -> None:
        nonlocal done
        with lock:
            done += 1
            if done % every == 0 or done == total:
                print(f'  {done}/{total} answers  {time.perf_counter() - start:.0f}s', flush=True)

    return on_answer


if __name__ == '__main__':
    main()
