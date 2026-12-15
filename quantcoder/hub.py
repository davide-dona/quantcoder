import pathlib

import huggingface_hub

from quantcoder import model_variants


def publish_variant(
    *,
    checkpoint_dir: pathlib.Path,
    model_card: str,
    license_path: pathlib.Path,
    repo_id: str,
    branch: str,
) -> str:
    """Upload a quantized checkpoint, its model card and its license to its own branch of the variants repo.

    Everything goes in one commit, so the branch never holds weights without their license.

    Args:
        checkpoint_dir: The directory of the saved checkpoint.
        model_card: The text of the card, saved as README.md.
        license_path: The base model's license file, saved as LICENSE.
        repo_id: The variants repo.
        branch: The variant's branch, which is the variant's name.

    Returns:
        str: The commit the upload created on the branch.
    """
    api = huggingface_hub.HfApi()
    api.create_repo(repo_id=repo_id, private=True, exist_ok=True)
    api.create_branch(repo_id=repo_id, branch=branch, exist_ok=True)
    # The card and the license replace any README.md or LICENSE the checkpoint was saved with
    operations = [
        huggingface_hub.CommitOperationAdd(
            path_in_repo=path.relative_to(checkpoint_dir).as_posix(),
            path_or_fileobj=path,
        )
        for path in sorted(checkpoint_dir.rglob("*"))
        if path.is_file()
        and path.relative_to(checkpoint_dir).as_posix() not in {"README.md", "LICENSE"}
    ]
    operations += [
        huggingface_hub.CommitOperationAdd(
            path_in_repo="README.md", path_or_fileobj=model_card.encode()
        ),
        huggingface_hub.CommitOperationAdd(
            path_in_repo="LICENSE", path_or_fileobj=license_path
        ),
    ]
    commit = api.create_commit(
        repo_id=repo_id,
        operations=operations,
        commit_message=f"Upload {branch}",
        revision=branch,
    )
    return commit.oid


def download_license(source: model_variants.WeightSource) -> pathlib.Path:
    """Return the local copy of a model's license file, downloading it if the cache does not hold it.

    Args:
        source: The repo and the commit or branch.

    Returns:
        Path: The LICENSE file.
    """
    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            source.repo_id, filename="LICENSE", revision=source.revision
        )
    )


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
