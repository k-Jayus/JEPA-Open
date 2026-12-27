# Primary fitted assets

Run `python scripts/download.py --profile core` from the code root to install the 14 [primary weights](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights/tree/63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8/checkpoints) and the [reproduction data](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data). The [weight list](../configs/release/0.1.0-rc1/weights.sha256) also covers 26 [historical files](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights/tree/63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8/legacy). Use `--profile all` to add those files or see the [distribution guide](../docs/DISTRIBUTION.md) for offline installation.

The **core** and **all** distribution profiles include the 14 fitted files in this folder. The **audit** profile can verify the archived studies without loading these files.

Read the [model card](../docs/MODEL_CARD.md) for tensor meanings and calibration budgets. Check the copy with `python scripts/export.py --check` from the project root. Use `python scripts/check_weights.py` to verify numerical reference and nullspace constraints. Keep the external predictor and vision checkpoints in a separate input directory as described in [ASSETS.md](../docs/ASSETS.md).

## Identifying the packaged correction

Supplementary Table S4 records the original `M_basis.npz` and `real_3.npz` separately. The release combines their deployment basis and three-round coefficients without changing the arrays. The SHA-256 of `checkpoints/refinement.npz` is `91ce441d5a9e37ee45634c0ec1820664493319675a73ebd04b37b992c467a1ee`. The similarly named `data/refinement.npz` contains four-way test records. Use the distribution checksums to verify original files and the numerical checks above to compare a new fit.

A fresh paper-sized fit can also supply compatible assets to the runner via `--weights outputs/rebuilt/fit`. Retain its fit receipt separately from the supplied inference files.
