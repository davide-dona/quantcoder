"""Convert the container image of every SWE-bench task to a SIF file on $SCRATCH, pulled at a recorded digest."""

import json
import os
import pathlib
import subprocess
import urllib.request

import datasets
import omegaconf
from minisweagent.run.benchmarks import swebench as mini_swe_agent_swebench

REPO_DIR = pathlib.Path(__file__).resolve().parents[2]
TASKS_CONFIG_PATH = REPO_DIR / "configs" / "swe_bench_tasks" / "verified_mini.yaml"
DIGESTS_PATH = REPO_DIR / "outputs" / "swe_bench_images_sif" / "image_digests.json"


def read_docker_hub_digest(image: str) -> str:
    """Return the digest Docker Hub serves for an image's tag.

    Args:
        image: The image as mini-swe-agent names it, such as `docker.io/swebench/<name>:latest`.

    Returns:
        str: The digest, such as `sha256:...`.
    """
    repository, tag = image.removeprefix("docker.io/").rsplit(":", 1)
    url = f"https://hub.docker.com/v2/repositories/{repository}/tags/{tag}"
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)["digest"]


if __name__ == "__main__":
    tasks = omegaconf.OmegaConf.load(TASKS_CONFIG_PATH)
    sif_dir = pathlib.Path(os.environ["SWE_BENCH_SIF_DIR"])
    sif_dir.mkdir(parents=True, exist_ok=True)
    DIGESTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    digests = json.loads(DIGESTS_PATH.read_text()) if DIGESTS_PATH.exists() else {}
    for task in datasets.load_dataset(tasks.hf_id, split=tasks.split):
        image = mini_swe_agent_swebench.get_swebench_docker_image_name(task)
        sif_path = sif_dir / f"{image.rsplit('/', 1)[1].split(':')[0]}.sif"
        if sif_path.exists() and image in digests:
            continue
        digest = read_docker_hub_digest(image)
        subprocess.run(
            [
                "singularity",
                "pull",
                "--force",
                str(sif_path),
                f"docker://{image.rsplit(':', 1)[0]}@{digest}",
            ],
            check=True,
        )
        digests[image] = digest
        DIGESTS_PATH.write_text(json.dumps(digests, indent=2, sort_keys=True) + "\n")
