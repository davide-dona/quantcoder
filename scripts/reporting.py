from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from quantcoder.figures import plot_kl_divergence_by_precision, plot_pass_at_1_by_precision, plot_pass_at_1_by_size
from quantcoder.runs import open_run, write_run_record
from quantcoder.sweep import collect_sequence_fidelity, collect_task_results
from quantcoder.tables import benchmark_table, fidelity_table


@hydra.main(version_base=None, config_path='../configs', config_name='reporting')
def main(config: DictConfig) -> None:
    output_root = Path(config.output_root)
    run_dir = output_root / 'reporting' / config.sweep / config.run_id
    if run_dir.exists():
        print(f'Already complete, skipping: {run_dir}')
        return
    benchmark_seed, fidelity_seed = np.random.SeedSequence(config.seed).generate_state(2)

    task_results = collect_task_results(output_root=output_root, sweep=config.sweep)
    sequence_fidelity = collect_sequence_fidelity(output_root=output_root, sweep=config.sweep)
    if task_results.empty:
        raise ValueError(f'No evaluation runs with run id {config.sweep} under {output_root}')

    with open_run(run_dir) as work_dir:
        write_run_record(
            work_dir,
            stage='reporting',
            resolved_config=OmegaConf.to_yaml(config, resolve=True),
            identity={'sweep': config.sweep},
        )
        benchmarks = benchmark_table(
            task_results,
            num_resamples=config.num_resamples,
            confidence=config.confidence,
            generator=np.random.default_rng(benchmark_seed),
        )
        benchmarks.to_csv(work_dir / 'benchmarks.csv', index=False)
        plot_pass_at_1_by_precision(benchmarks, path=work_dir / 'pass_at_1_by_precision.png')
        plot_pass_at_1_by_size(benchmarks, path=work_dir / 'pass_at_1_by_size.png')
        shown = ['benchmark', 'model', 'variant', 'weight_gb', 'pass_at_1', 'pass_at_1_low', 'pass_at_1_high']
        print(benchmarks[[*shown, 'delta', 'mcnemar_p']].to_string(index=False, float_format='{:.3f}'.format))

        if not sequence_fidelity.empty:
            fidelity = fidelity_table(
                sequence_fidelity,
                num_resamples=config.num_resamples,
                confidence=config.confidence,
                generator=np.random.default_rng(fidelity_seed),
            )
            fidelity.to_csv(work_dir / 'fidelity.csv', index=False)
            plot_kl_divergence_by_precision(fidelity, path=work_dir / 'kl_divergence_by_precision.png')
            print()
            print(
                fidelity[['model', 'variant', 'perplexity', 'reference_perplexity', 'kl_divergence', 'top1_agreement']]
                .to_string(index=False, float_format='{:.4f}'.format)
            )

    print(f'Run directory: {run_dir}')


if __name__ == '__main__':
    main()
