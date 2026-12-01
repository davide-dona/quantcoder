import pathlib

import huggingface_hub

from quantcoder import model_variants


def publish_variant(*, checkpoint_dir: pathlib.Path, repo_id: str, branch: str) -> str:
    """Upload a quantized checkpoint to its own branch of the variants repo.

    Args:
        checkpoint_dir: The directory of the saved checkpoint.
        repo_id: The variants repo.
        branch: The variant's branch, which is the variant's name.

    Returns:
        str: The commit the upload created on the branch.
    """
    api = huggingface_hub.HfApi()
    api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
    api.create_branch(repo_id=repo_id, branch=branch, exist_ok=True)
    commit = api.upload_folder(
        folder_path=checkpoint_dir,
        repo_id=repo_id,
        revision=branch,
        commit_message=f"Upload {branch}",
    )
    return commit.oid


def download_weights(source: model_variants.WeightSource) -> pathlib.Path:
    """Return the local snapshot of a model, downloading it if the cache does not hold it.

    Args:
        source: The repo and the commit or branch.

    Returns:
        Path: The snapshot directory. Its name is the commit it holds.
    """
    return pathlib.Path(
        huggingface_hub.snapshot_download(
            source.repo_id,
            revision=source.revision,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
        )
    )


def download_dataset(*, hf_id: str, revision: str, allow_patterns: str) -> pathlib.Path:
    """Return the local snapshot of a dataset, downloading it if the cache does not hold it.

    Args:
        hf_id: The dataset's Hub id.
        revision: The pinned dataset commit.
        allow_patterns: The glob of the files downloaded.

    Returns:
        Path: The snapshot directory.
    """
    return pathlib.Path(
        huggingface_hub.snapshot_download(
            hf_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
