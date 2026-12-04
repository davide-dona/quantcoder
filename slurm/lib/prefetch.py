"""Download what the offline Leonardo jobs read into the Hugging Face cache, through the functions the stages call."""

import argparse
import concurrent.futures
import pathlib

import omegaconf

from quantcoder import hub, model_variants

CONFIGS_DIR = pathlib.Path(__file__).resolve().parents[2] / "configs"


def download_every_variant_weights() -> None:
    """Download the official checkpoint of every base model and every quantized variant's branch, 8 at a time."""
    hf_repo = omegaconf.OmegaConf.load(CONFIGS_DIR / "hf_repo" / "quantcoder.yaml")
    quantization_dir = CONFIGS_DIR / "quantization"
    methods = [
        omegaconf.OmegaConf.load(path)
        for path in sorted((quantization_dir / "method").glob("[!_]*.yaml"))
    ]
    precisions = [
        omegaconf.OmegaConf.load(path)
        for path in sorted((quantization_dir / "precision").glob("*.yaml"))
    ]
    sources = []
    for model_path in sorted((CONFIGS_DIR / "models").glob("*.yaml")):
        model = omegaconf.OmegaConf.load(model_path)
        base = model_variants.WeightSource.from_config(model)
        for method in methods:
            for precision in precisions:
                quantization = omegaconf.OmegaConf.create(
                    {"method": method, "precision": precision}
                )
                try:
                    variant = model_variants.ModelVariant.from_config(
                        model, quantization
                    )
                except ValueError:
                    continue
                sources.append(
                    variant.weight_source(base=base, hf_repo_id=hf_repo.repo_id)
                )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(hub.download_weights, sources))


def download_every_corpus() -> None:
    """Download and split every corpus, so the held-out rows load offline."""
    from quantcoder import corpus

    for path in sorted((CONFIGS_DIR / "corpus").glob("*.yaml")):
        corpus.heldout_rows(omegaconf.OmegaConf.load(path))


def download_every_livecodebench_problem_set() -> None:
    """Download every LiveCodeBench problem set, with the tests its grading runs."""
    from quantcoder.benchmarks.livecodebench import problems

    for path in sorted((CONFIGS_DIR / "livecodebench_problems").glob("*.yaml")):
        problems.load_problems(omegaconf.OmegaConf.load(path))


DOWNLOADS = {
    "weights": download_every_variant_weights,
    "corpus": download_every_corpus,
    "livecodebench_problems": download_every_livecodebench_problem_set,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", nargs="+", choices=DOWNLOADS)
    for name in parser.parse_args().downloads:
        DOWNLOADS[name]()
