import dataclasses
import pathlib

import huggingface_hub


@dataclasses.dataclass
class TaskSet:
    """The SWE-bench dataset that both the agent and the harness load the tasks from.

    Attributes:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        split: The split the tasks are in.
    """

    hf_id: str
    revision: str
    split: str


def download_tasks(task_set: TaskSet) -> pathlib.Path:
    """Return the local copy of a task set, downloading it if the cache does not hold it.

    Args:
        task_set: The dataset and its pinned commit.

    Returns:
        Path: The absolute path of the dataset's directory, which `datasets.load_dataset` reads.
    """
    return pathlib.Path(
        huggingface_hub.snapshot_download(
            task_set.hf_id, repo_type="dataset", revision=task_set.revision
        )
    ).resolve()
