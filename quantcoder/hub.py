from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

from quantcoder.model_variants import WeightSource


def publish_variant(*, checkpoint_dir: Path, repo_id: str, branch: str) -> str:
    """Upload a quantized checkpoint to its own branch of the variants repo.

    Args:
        checkpoint_dir: The directory of the saved checkpoint.
        repo_id: The variants repo.
        branch: The variant's branch, which is the variant's name.

    Returns:
        str: The commit the upload created on the branch.
    """
    api = HfApi()
    api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
    api.create_branch(repo_id=repo_id, branch=branch, exist_ok=True)
    commit = api.upload_folder(
        folder_path=checkpoint_dir,
        repo_id=repo_id,
        revision=branch,
        commit_message=f"Upload {branch}",
    )
    return commit.oid


def download_weights(source: WeightSource) -> Path:
    """Return the local snapshot of a model, downloading it if the cache does not hold it.

    Args:
        source: The repo and the commit or branch.

    Returns:
        Path: The snapshot directory. Its name is the commit it holds.
    """
    return Path(
        snapshot_download(
            source.repo_id,
            revision=source.revision,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
        )
    )


def download_dataset(*, hf_id: str, revision: str, allow_patterns: str) -> Path:
    """Return the local snapshot of a dataset, downloading it if the cache does not hold it.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        allow_patterns: The glob of the files downloaded.

    Returns:
        Path: The snapshot directory.
    """
    return Path(
        snapshot_download(
            hf_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
