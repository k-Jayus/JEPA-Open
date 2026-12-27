# Historical studies and supplementary 3D evidence

Keep these records separate from the new paired confirmation samples. [historical/extra.py](../src/jepa_open/historical/extra.py) reproduces the archived comparisons. A complete replay uses only NumPy and SciPy.

```bash
python reproduce.py --experiment historical --mode verify
python scripts/reach.py
python scripts/diagnostics.py
```

## Coverage

| Directory | What is included | What the executable reproduction checks |
|---|---|---|
| `v1` | Five groups of independent units, draw digests, decision rules, original result fields, V21 and optional earlier heads | 54 planned comparisons using the original 20,000 bootstrap draws. The draw order and fields are compared with the archive |
| `v2` | Fixed and feedback records, the 13-test reference table and optional calibrated kernels | The primary gate and its conditional secondary decisions, with historical L1 and block-only results preserved |
| `response` | Earlier five-vector comparisons and optional earlier joint heads | Two distinct MM families with 20 and 14 tests. The 12-test independent VV family is under `vit` in the primary runner |
| `fair/reach` | Tool-center positions, controls, target coordinates, pilot masks and per-case summaries | Paired feedback distances for 48 Reach starts, including the 42-start non-pilot subset |
| `fair/redirection` | Reference coefficients, target labels, aligned test inputs, head parameters, planner endpoint clouds, actions, resulting states and per-layout rows | Independent linear fitting and replay for Reach and Reach-Wall. Choice precedes lookup of the stored simulator outcome |

## Reading the 3D reproduction

[reach.py](../scripts/reach.py) reads the initial per-encoder reference coefficients in `calibration.npz` and the 2,048 marker labels in `heads.npz`. It fits M, D, V, MD, MV, DV and MDV and independently reconstructs the five shuffle orders. All map coefficients must match to within 1e−10. The archived hand baseline stays fixed. The script then reads `evaluation.npz`, checks the new static layouts and regenerates the ten selected command IDs from each set of 300 planner candidates. Their mean commands must match exactly. The physical evaluation uses the corresponding recorded states in `action.npz`. No FAIR checkpoint, MuJoCo installation or new 3D rollout is required for this analysis.

The full distribution includes the large front-end matrices under `fair/weights/mw_reach/`. `front_D.npz` and `front_J.npz` represent the two source preprocessing conventions. `front_M.npz` and `front_V.npz` are alternative local maps. They use 256 patches and an independent 3D reference system. The 196-patch PushT decoder is incompatible with these matrices.

## Historical archive of the compact models X and P

We trained the compact world models X and P for an earlier exploratory study. The paper excludes these results from its evidence. The [archived results](compact/replication.csv) cover five fits with different seeds and 2,048 paired layouts per model. The `historical` command reports bootstrap summaries conditional on those fits under `historical.compact`. The [compact adapter](compact/interface.py) loads the optional X/P weights with a frozen MobileNet.

## Reading the source records

[source/index.json](source/index.json) lists selected original research modules by study and checksum. Each `.py.txt` record preserves a first-party source file for inspection, including its historical imports and relative cache names. They illustrate original planning, generation, fitting, controls and analysis. Research launch scripts, machine state, ephemeral workers, and intermediate caches have been left out. Use the portable Python entry points above for executable results.

The older kernel fits document unsuccessful approaches. A post-hoc reinterpretation, closed secondary gate or descriptive interval retains its original status. These outcomes do not change the family of 44 formal J/H comparisons or the five independent matching tests.
