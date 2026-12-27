# Assemble and verify JEPA Open

Start with [JEPA Open on GitHub](https://github.com/k-Jayus/JEPA-Open). Version `0.1.0-rc1` includes the offline viewer, feature example, result tables and checksums. Run these commands from the code checkout with Python 3.10. The installer uses the Python standard library and accepts either public Hugging Face downloads or local copies.

## Three repositories

| Repository | Payload | Independent SHA-256 list |
|---|---|---|
| GitHub · `JEPA-Open` | Code, documentation, result tables, the ResNet-50 example, the offline viewer and release metadata | [GitHub](../configs/release/0.1.0-rc1/github.sha256) |
| [Hugging Face Datasets · JEPA-Open-Data](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data) | 25 primary archives under `data/` and 17 historical archives under `legacy/` | [Dataset](../configs/release/0.1.0-rc1/data.sha256) |
| [Hugging Face Models · JEPA-Open-Weights](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights) | 14 primary files under `checkpoints/` and 26 additional historical weights under `legacy/` | [Weights](../configs/release/0.1.0-rc1/weights.sha256) |

All paths are relative to each repository root. The GitHub list covers the source files and both binary lists, excluding itself. The [dataset manifest](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data/blob/19093b10ecbb0e5c14502ab1ad5e9ba771348e16/SHA256SUMS) and [weight manifest](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights/blob/63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8/SHA256SUMS) on the Hub match these binary lists. Keep the cards and licenses with their respective downloads. The [third-party assets](ASSETS.md) have a separate manifest.

## Assemble a checkout

Check the files already present with `python scripts/export.py --check`. A code-only checkout passes as `code`. It supports the [offline viewer](../demos/index.html) and [feature-only example](ENCODERS.md#try-the-math-on-cpu). The command detects and checks any added tiers. A partially installed tier will report missing files. For [custom experiments](EXTENDING.md#change-the-policy-mix), copy the templates to `outputs/configs/` before editing. The installer verifies the shipped templates and ignores your working copies.

Choose the smallest profile that fits your task.

| Profile | Added to the code | What it supports |
|---|---|---|
| `audit` | Dataset · 42 files | Recompute statistics with NumPy and SciPy. [Rebuild the fitted components](RUNNING.md#rebuilding-the-fitted-components) with the supplied sampling records, live environment, upstream models and training videos |
| `core` | Audit plus 14 primary fitted files | Fresh predictions for the paper and the custom encoder with the required upstream inputs |
| `all` | Core plus 26 optional historical weights | Include earlier readouts, compact adapters and fitted 3D maps |

### From public Hub revisions

Choose one profile. The [installer](../scripts/download.py) pins [data `19093b1`](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data/tree/19093b10ecbb0e5c14502ab1ad5e9ba771348e16) and [weights `63a0d19`](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights/tree/63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8) by their full commit IDs. Public downloads work without a Hub account.

```bash
# Study records for the CPU audit (296 MB)
python scripts/download.py --profile audit

# Study records and primary weights (1.34 GB in total)
python scripts/download.py --profile core

# Study records and all weights, including historical models (3.87 GB in total)
python scripts/download.py --profile all
```

Rerun a command to resume. The installer skips matching files and verifies the SHA-256 of each new file before installing it. If an existing file differs, the installer stops and leaves that file in place. Use `python scripts/download.py --profile audit --check` to check the audit files without network access or writes. To specify an alternative source, pass `--data-repo owner/repository@revision` or `--weights-repo owner/repository@revision`. The same checksums apply.

For fresh predictions, follow the [live setup](ASSETS.md) separately. `scripts/assets.py` handles external models and videos.

### From local files

Point to the roots of the dataset and model copies. Each should retain the directory layout in its checksum list. With the data available, a CPU audit takes only the first three commands.

```bash
python scripts/download.py --profile audit --data-dir /path/to/JEPA-Open-Data
python -m pip install -r requirements-verify.txt
python reproduce.py --experiment matching --mode verify

# Optional upgrades from the same checkout
python scripts/download.py --profile core --weights-dir /path/to/JEPA-Open-Weights
python scripts/download.py --profile all --weights-dir /path/to/JEPA-Open-Weights
```

For a single-step install, pass both `--data-dir` and `--weights-dir` with `core` or `all`. Both paths may point to the same complete local export. Only listed research files are copied. The two sources can share a `legacy/` directory without overwriting one another's files.

## Export a fixed local copy

Use this optional step after assembly. Local profiles control file inclusion. The [four reproduction levels](../README.md#four-reproduction-levels) describe the scientific computation.

```bash
python scripts/export.py --profile audit --destination ../jepa-audit
python scripts/export.py --profile core --destination ../jepa-primary
python scripts/export.py --profile all --destination ../jepa-complete
```

The [exporter](../scripts/export.py) checks the versioned file sets and digests before creating a new destination. It rejects links and unknown project files. Local assets, caches, logs and run outputs stay outside the export. Each export contains its own `DISTRIBUTION.json` and `SHA256SUMS` covering that specific profile. Keep these two files together in the exported directory. To upgrade an export, add files to the original checkout and export to a fresh destination.

```bash
cd ../jepa-complete
python scripts/export.py --check
python scripts/accept.py
```

The [acceptance run](ACCEPTANCE.md) requires at least the dataset and the audit dependencies. It runs locally. No step publishes a repository.

## Maintaining a release

- Start from the reviewed repository lists. Keep the root `DISTRIBUTION.json`, `SHA256SUMS` and internal `acceptance.json` out of Git. The [.gitignore](../.gitignore) also excludes binary research inputs and fitted files.
- Include the [citation](../CITATION.cff), [MIT license](../LICENSE) and [third-party notices](../NOTICE.md). Preserve file bytes and line endings. Keep original networks and videos outside the three repositories.
- After editing release files, including URLs in documentation or the Hub settings in `scripts/download.py`, regenerate `github.sha256` from the reviewed paths and rebuild any local exports. Verify the checkout and exports before tagging.
- For a new version, review additions and removals explicitly. Update the release version and the two binary lists first. Then hash the approved code paths including both lists and excluding `github.sha256` itself. Check all profiles independently and keep their receipts with that version.
