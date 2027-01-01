import pathlib

import huggingface_hub

from quantcoder import model_variants

# The model repo that holds every quantized variant, each on the branch of its name.
VARIANTS_REPO = "446f6e6e79/quantcoder"


def publish_variant(
    *,
    variant: model_variants.ModelVariant,
    checkpoint_dir: pathlib.Path,
    model_card: str,
    license_path: pathlib.Path,
) -> str:
    """Upload a quantized checkpoint, its model card and its license to the variant's branch.

    Everything goes in one commit, so the branch never holds weights without their license.

    Args:
        variant: The quantized variant.
        checkpoint_dir: The directory of the saved checkpoint.
        model_card: The text of the card, saved as README.md.
        license_path: The base model's license file, saved as LICENSE.

    Returns:
        str: The commit the upload created on the branch.
    """
    api = huggingface_hub.HfApi()
    api.create_repo(repo_id=VARIANTS_REPO, private=True, exist_ok=True)
    api.create_branch(repo_id=VARIANTS_REPO, branch=variant.name, exist_ok=True)
    # The card and the license replace any README.md or LICENSE the checkpoint was saved with
    files: dict[str, pathlib.Path | bytes] = {
        path.relative_to(checkpoint_dir).as_posix(): path
        for path in sorted(checkpoint_dir.rglob("*"))
        if path.is_file()
    }
    files |= {"README.md": model_card.encode(), "LICENSE": license_path}
    commit = api.create_commit(
        repo_id=VARIANTS_REPO,
        operations=[
            huggingface_hub.CommitOperationAdd(
                path_in_repo=path_in_repo, path_or_fileobj=content
            )
            for path_in_repo, content in files.items()
        ],
        commit_message=f"Upload {variant.name}",
        revision=variant.name,
    )
    return commit.oid


def download_license(base_model: model_variants.BaseModel) -> pathlib.Path:
    """Return the local copy of a base model's license, downloading it if the cache does not hold it.

    Args:
        base_model: The base model.

    Returns:
        Path: The LICENSE file.
    """
    return pathlib.Path(
        huggingface_hub.hf_hub_download(
            base_model.hf_id, filename="LICENSE", revision=base_model.revision
        )
    )


def download_base_weights(base_model: model_variants.BaseModel) -> pathlib.Path:
    """Return the local snapshot of an official checkpoint, downloading it if the cache does not hold it.

    Args:
        base_model: The base model.

    Returns:
        Path: The snapshot directory. Its name is the commit it holds.
    """
    return _download_weights(repo_id=base_model.hf_id, revision=base_model.revision)


def download_variant_weights(
    *, variant: model_variants.ModelVariant, base_model: model_variants.BaseModel
) -> pathlib.Path:
    """Return the local snapshot of a variant, downloading it if the cache does not hold it.

    Args:
        variant: The variant.
        base_model: The base model of the variant.

    Returns:
        Path: The snapshot directory, of the official checkpoint when the variant is the
            baseline. Its name is the commit it holds.
    """
    if variant.is_baseline:
        return download_base_weights(base_model)
    return _download_weights(repo_id=VARIANTS_REPO, revision=variant.name)


def _download_weights(*, repo_id: str, revision: str) -> pathlib.Path:
    """Return the local snapshot of a model repo's weights, config and tokenizer."""
    return pathlib.Path(
        huggingface_hub.snapshot_download(
            repo_id,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
        )
    )
