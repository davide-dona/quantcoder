# configs

Hydra configuration. One root file per stage, named after its script in `scripts/`, plus groups of interchangeable choices.

- `model/`: a Hub id with a pinned revision and the short `name` used in output paths.
- `method/`: a quantization method as an llm-compressor recipe, a list of modifiers that Hydra instantiates.
- `corpus/`: the text corpus for calibration and fidelity, with the seed and size that fix its split.
- `quiet.yaml`: turns off Hydra's own log files and output folders. Every root file includes it.

Rules:

- A group exists only where there are real alternatives to choose from and each alternative bundles several values, such as a model's Hub id and revision. A choice between plain names is a field in the root file of its stage, as `benchmark` is in `inference.yaml`, and so is a single value.
- Mark a value `???` when no default is safe. `model`, `method`, `num_bits`, `benchmark`, and upstream run paths are required.
- `name` fields become directory names and identities in reports. Never rename one after runs exist.
- Every quantizing modifier in `method/` takes its `targets`, `ignore`, and `config_groups` from `scheme` in `quantization.yaml` by interpolation. The scheme must stay identical across methods, so never set those fields in a method file.
- `corpus/` has one entry and is still a group, because `quantization.yaml` and `fidelity.yaml` must read the same values. Changing `split_seed` or `heldout_size` moves rows between the calibration pool and the held-out set and invalidates every existing quantization and fidelity run.
- To add a model, look up the commit hash of the revision on the Hub and pin it. Never use a branch name such as `main`.
