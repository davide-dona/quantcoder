import pathlib

import huggingface_hub

from quantcoder import variants

# The model repo that holds every quantized variant, each on the branch of its name.
QUANTIZED_MODELS_REPO = "446f6e6e79/quantcoder"


def download_base_model(base_model: variants.BaseModel) -> pathlib.Path:
    """Return the official BF16 checkpoint of a base model, downloading it if the cache does not hold it.

    Args:
        base_model: The base model.

    Returns:
        Path: The directory of the weights, config and tokenizer.
    """
    return _download_checkpoint(repo_id=base_model.hf_id, revision=base_model.revision)


def download_variant(variant: variants.ModelVariant) -> pathlib.Path:
    """Return the published checkpoint of a variant, downloading it if the cache does not hold it.

    Args:
        variant: The variant. The BF16 baseline's checkpoint is the base model's official one.

    Returns:
        Path: The directory of the weights, config and tokenizer.
    """
    if variant.is_baseline:
        return download_base_model(variant.base_model)
    return _download_checkpoint(repo_id=QUANTIZED_MODELS_REPO, revision=variant.name)


def upload_quantized_model(
    *,
    variant: variants.ModelVariant,
    checkpoint_dir: pathlib.Path,
    corpus_hf_id: str,
    num_samples: int,
    max_seq_length: int,
) -> str:
    """Upload a quantized checkpoint, its model card and its license to the variant's branch on the Hub.

    Everything goes in one commit, so the branch never holds weights without their license.

    Args:
        variant: The quantized variant.
        checkpoint_dir: The directory of the saved checkpoint.
        corpus_hf_id: The Hub id of the dataset the calibration samples were drawn from.
        num_samples: How many calibration samples were used.
        max_seq_length: The length in tokens each calibration sample was cut to.

    Returns:
        str: The commit the upload created on the branch.
    """
    model_card = _model_card(
        variant=variant,
        corpus_hf_id=corpus_hf_id,
        num_samples=num_samples,
        max_seq_length=max_seq_length,
    )
    license_path = huggingface_hub.hf_hub_download(
        variant.base_model.hf_id,
        filename="LICENSE",
        revision=variant.base_model.revision,
    )
    # The card and the license replace any README.md or LICENSE the checkpoint was saved with
    files: dict[str, str | pathlib.Path | bytes] = {
        path.relative_to(checkpoint_dir).as_posix(): path
        for path in sorted(checkpoint_dir.rglob("*"))
        if path.is_file()
    }
    files |= {"README.md": model_card.encode(), "LICENSE": license_path}
    api = huggingface_hub.HfApi()
    api.create_repo(repo_id=QUANTIZED_MODELS_REPO, private=True, exist_ok=True)
    api.create_branch(repo_id=QUANTIZED_MODELS_REPO, branch=variant.name, exist_ok=True)
    commit = api.create_commit(
        repo_id=QUANTIZED_MODELS_REPO,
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


def _download_checkpoint(*, repo_id: str, revision: str) -> pathlib.Path:
    """Return the local snapshot of a model repo's weights, config and tokenizer."""
    return pathlib.Path(
        huggingface_hub.snapshot_download(
            repo_id,
            revision=revision,
            allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"],
        )
    )


def _model_card(
    *,
    variant: variants.ModelVariant,
    corpus_hf_id: str,
    num_samples: int,
    max_seq_length: int,
) -> str:
    """Fill in the model card of a quantized variant, which says what was changed from the base model."""
    template = pathlib.Path(__file__).with_name("model_card.md").read_text()
    return template.format(
        variant=variant,
        method=variant.quantization.method.upper(),
        corpus_hf_id=corpus_hf_id,
        num_samples=num_samples,
        max_seq_length=max_seq_length,
        quantized_models_repo=QUANTIZED_MODELS_REPO,
    )
