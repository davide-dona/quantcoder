import dataclasses
import pathlib
from typing import Self

from quantcoder import model_variants, runs
from quantcoder.hub import checkpoints


@dataclasses.dataclass(frozen=True, slots=True)
class VariantWeights:
    """The checkpoint a variant is loaded from.

    Attributes:
        dir: The directory of the checkpoint.
        version: The commit on the Hub, or the start time of the quantize run for a local checkpoint.
    """

    dir: pathlib.Path
    version: str

    @classmethod
    def of(
        cls,
        *,
        variant: model_variants.ModelVariant,
        local: bool,
    ) -> Self:
        """Return the weights of a variant, downloading them from the Hub unless they are local.

        Args:
            variant: The variant.
            local: Whether to use the checkpoint of the local quantize run instead of the
                published one.

        Returns:
            Self: The weights, present on this machine.

        Raises:
            ValueError: If local weights are requested for the BF16 baseline.
            FileNotFoundError: If local weights are requested but the variant was not quantized here.
        """
        if not local:
            weights_dir = checkpoints.download_variant_weights(variant)
            return cls(dir=weights_dir, version=weights_dir.name)
        if variant.is_baseline:
            raise ValueError(
                "The BF16 baseline is not quantized, so it has no local weights"
            )
        quantize_run = runs.StageRun(stage=runs.Stage.QUANTIZE, variant=variant)
        if not quantize_run.dir.exists():
            raise FileNotFoundError(
                f"{quantize_run.dir} does not exist: run scripts/quantize.py for {variant.name} first"
            )
        return cls(
            dir=quantize_run.dir / runs.CHECKPOINT_DIR_NAME,
            version=quantize_run.read_record()["started_at"],
        )
