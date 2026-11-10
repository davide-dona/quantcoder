from collections import Counter
from pathlib import Path

import hydra
from evalplus.sanitize import sanitize
from omegaconf import DictConfig, OmegaConf

from quantcoder.benchmarks import TestStatus, load_expected_outputs, load_problems, run_tests
from quantcoder.outcomes import OUTCOMES, classify_outcome
from quantcoder.runs import open_run, read_identity, read_jsonl, write_json, write_jsonl, write_run_record


@hydra.main(version_base=None, config_path='../configs', config_name='evaluation')
def main(config: DictConfig) -> None:
    inference_run = Path(config.inference_run)
    identity = read_identity(inference_run)
    run_dir = (
        Path(config.output_root)
        / 'evaluation'
        / identity['benchmark']
        / identity['model']
        / identity['variant']
        / config.run_id
    )
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir, stage='evaluation', resolved_config=OmegaConf.to_yaml(config, resolve=True), identity=identity
        )
        samples = read_jsonl(inference_run / 'samples.jsonl')
        problems = load_problems(benchmark=identity['benchmark'])
        expected_outputs = load_expected_outputs(benchmark=identity['benchmark'], problems=problems)

        solutions = {
            sample['task_id']: sanitize(sample['completion'], problems[sample['task_id']]['entry_point'])
            for sample in samples
        }
        test_settings = {
            'benchmark': identity['benchmark'],
            'problems': problems,
            'expected_outputs': expected_outputs,
            'num_workers': config.num_workers,
            'min_time_limit': config.min_time_limit,
            'gt_time_limit_factor': config.gt_time_limit_factor,
        }
        # A sandbox that cannot start reports every solution as a timeout, so check it on a known answer first.
        probe_id = samples[0]['task_id']
        probe_solution = problems[probe_id]['prompt'] + problems[probe_id]['canonical_solution']
        probe_status = run_tests(solutions={probe_id: probe_solution}, **test_settings)[probe_id]
        if probe_status != TestStatus(base='pass', plus='pass'):
            raise RuntimeError(
                f'The EvalPlus sandbox scores the reference solution of {probe_id} as {probe_status}, '
                'so its verdicts cannot be trusted on this machine'
            )

        variant = f'{identity["model"]} {identity["variant"]}'
        print(f'Testing {len(solutions)} {identity["benchmark"]} solutions of {variant}')
        statuses = run_tests(solutions=solutions, **test_settings)

        results = [
            {
                'task_id': sample['task_id'],
                'solution': solutions[sample['task_id']],
                'base_status': statuses[sample['task_id']].base,
                'plus_status': statuses[sample['task_id']].plus,
                'outcome': classify_outcome(
                    completion=sample['completion'],
                    base_status=statuses[sample['task_id']].base,
                    plus_status=statuses[sample['task_id']].plus,
                ),
            }
            for sample in samples
        ]
        outcome_counts = Counter(result['outcome'] for result in results)
        summary = {
            'num_tasks': len(results),
            'pass_at_1': outcome_counts['passed'] / len(results),
            'base_pass_at_1': sum(result['base_status'] == 'pass' for result in results) / len(results),
            'outcomes': {outcome: outcome_counts[outcome] for outcome in OUTCOMES},
        }
        write_jsonl(work_dir / 'results.jsonl', results)
        write_json(work_dir / 'summary.json', summary)

    print(f'pass@1 {summary["pass_at_1"]:.3f}  base pass@1 {summary["base_pass_at_1"]:.3f}  {summary["outcomes"]}')
    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
