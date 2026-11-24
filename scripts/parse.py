import json
from dataclasses import dataclass
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import MISSING

from quantcoder.analysis.sweep import collect_runs, finished_runs
from quantcoder.benchmarks.livecodebench import Generations
from quantcoder.benchmarks.swe_agent import Trajectories, parse_trajectories
from quantcoder.benchmarks.swebench import Resolutions
from quantcoder.config import store_stage_schema
from quantcoder.quantization.fidelity import SequenceComparisons
from quantcoder.runs import read_run_record
from quantcoder.serving.usage_log import COLUMNS as USAGE_COLUMNS
from quantcoder.serving.usage_log import read_usage_log

_MEMORY_COLUMNS = {'weight_gib': 'float64', 'cache_gib': 'float64', 'context_length': 'int64'}


@dataclass
class ParseConfig:
    output_root: str = 'outputs'
    # The decoding of each LiveCodeBench run, as named in configs/serving/decoding.
    sampled_decoding: str = 'qwen_nonthinking'
    greedy_decoding: str = 'greedy'
    tables_dir: str = MISSING


store_stage_schema('parse_schema', ParseConfig)


@hydra.main(version_base=None, config_path='../configs', config_name='stages/parse')
def main(config: ParseConfig) -> None:
    root = Path(config.output_root)
    tables_dir = Path(config.tables_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    livecodebench_runs = finished_runs(root / 'livecodebench', depth=2)
    serve_runs = finished_runs(root / 'serve', depth=3)
    tables = {
        'livecodebench_sampled': collect_runs(
            [run for run in livecodebench_runs if run.name == config.sampled_decoding],
            read=lambda run: Generations.load(run / 'generations.parquet').frame,
            columns=Generations.COLUMNS,
        ),
        'livecodebench_greedy': collect_runs(
            [run for run in livecodebench_runs if run.name == config.greedy_decoding],
            read=lambda run: Generations.load(run / 'generations.parquet').frame,
            columns=Generations.COLUMNS,
        ),
        'trajectories': collect_runs(
            finished_runs(root / 'swe_agent', depth=1),
            read=lambda run: parse_trajectories(run / 'trajectories').frame,
            columns=Trajectories.COLUMNS,
        ),
        'resolutions': collect_runs(
            finished_runs(root / 'evaluate_swe', depth=1),
            read=lambda run: Resolutions.load(run / 'resolutions.parquet').frame,
            columns=Resolutions.COLUMNS,
        ),
        'fidelity': collect_runs(
            finished_runs(root / 'fidelity', depth=1),
            read=lambda run: SequenceComparisons.load(run / 'sequences.parquet').frame,
            columns=SequenceComparisons.COLUMNS,
        ),
        'requests': collect_runs(
            [run for run in serve_runs if (run / 'requests.jsonl').exists()],
            read=_read_requests,
            columns={'session': 'string', **USAGE_COLUMNS},
        ),
        'memory': collect_runs(
            [run for run in serve_runs if (run / 'memory.json').exists()],
            read=lambda run: pd.DataFrame([json.loads((run / 'memory.json').read_text())]),
            columns=_MEMORY_COLUMNS,
        ),
    }
    for name, table in tables.items():
        table.to_parquet(tables_dir / f'{name}.parquet', index=False)
        print(f'{name}: {len(table)} rows from {table["variant"].nunique()} variants')


def _read_requests(run_dir: Path) -> pd.DataFrame:
    """Read a server run's usage log, tagged with the client the server was started for."""
    requests = read_usage_log(run_dir / 'requests.jsonl')
    requests['session'] = read_run_record(run_dir)['identity']['session']
    return requests


if __name__ == '__main__':
    main()
