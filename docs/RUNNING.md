# Running and validating the experiments

## Audit first

Run from the project root in a fresh Python 3.10 environment with [installed dependencies](ASSETS.md). Keep assertions enabled. `python scripts/accept.py` checks the export inventory, executes the applicable tests, recomputes all registered statistics, runs the diagnostic analyses and re-fits the supplementary 3D readouts. Copies with the primary weights also get the matrix checks. The command creates a new folder under `outputs/` and prints its location. The completed receipt is `acceptance.json`. A failed step returns a nonzero exit code and leaves its earlier outputs available for diagnosis.

| Command | Work performed |
|---|---|
| `python reproduce.py --mode verify` | All primary and historical rows. No model download or simulation |
| `python scripts/accept.py --live` | Offline gates plus live matching, resume, two J shards and a YAML experiment |
| `python scripts/accept.py --all-examples --reconstruct` | Adds all small studies and the end-to-end miniature fit |
| `python scripts/reference_scaling.py --strict` | Separate V21 validation on raw videos, including subset re-centering |
| `python reproduce.py --help` | Current command-line options for paper runs |

## Planning conventions

- **Search** uses the released CEM initialization. Full mode uses 30 rounds of 300 proposals and 30 elites. The small example uses 2 rounds of 32 proposals and 4 elites. Control inputs for this experiment come from the fixed original input bank and a regenerated PyTorch draw sequence. A small search has `compared=0`, even if `--strict` is present.
- **Fixed choice** compares 64 candidate paths of 25 controls from one start. In matched banks, the goal path and candidate paths are sampled independently conditional on a shared terminal pusher position and velocity. For matched banks, the maximum terminal Euclidean distance in pusher position and the maximum in velocity must each be strictly below 0.0003. The full runner simulates all candidates. The small runner scores all 64 and simulates the selected set. Predictions are shared within a distinct observation encoding.
- **Four-way choice** (Q2048) uses four paths constructed from the layout geometry. The scorer ranks them without the realized simulator outcomes. Each of the 2,048 layouts supplies four start–goal combinations.
- **Feedback** (L512) uses the released score and prediction horizons 25, 20, 15, 10, 5. The repeated-image controls hold the start image while updating proprioception.
- **Closed** (H) and **matching** replan five times. Each decision predicts 25 controls from a fresh single-frame observation, selects one of 64 commands and executes five controls. There are 48 smooth, 15 short and one stationary proposal in each bank. At time 20 the plan extends to time 45. The physical endpoint is time 25. [Final-step summaries](../results/diagnostics/S19-last-five.csv) help separate immediate and long-horizon behavior.
- Policies have independent simulation states. Reuse is restricted to the same observation map, executed prefix, image, proprioception, round and candidate bank. After divergence each policy follows its own branch. The fixed target image can be encoded once. The target vector depends on the current start and is recalculated after each replan.

## A full run, shards and resume

```bash
python reproduce.py --experiment single --mode full --output outputs/j
python reproduce.py --experiment single --mode full --output outputs/j --resume
```

For multiple GPUs run one process per device. Use identical settings, imported files and a common output directory. In separate shells the following commands split matching starts by alternating indices.

```bash
CUDA_VISIBLE_DEVICES=0 python reproduce.py --mode full --experiment matching --shard 0/2 --device cuda --output outputs/xcal
CUDA_VISIBLE_DEVICES=1 python reproduce.py --mode full --experiment matching --shard 1/2 --device cuda --output outputs/xcal
```

After both finish, run the merge once.

```bash
python reproduce.py --mode merge --experiment matching --output outputs/xcal --strict
```

- `--start` and `--count` select a contiguous zero-based interval before sharding. Use the same interval in every shard. `--start 245 --count 2` is a bounded two-row test of J. With `--experiment all`, an interval must fit every study.
- `run.json` records the study, selected indices, runtime and software versions, device model, source and weight fingerprints, batch size and detail settings. `rows/NNNNN.json` carries the run digest and a digest of its contents. Resume validates the receipt and existing rows. Merge rejects missing, altered, unrecognized and incompatible rows. Keep one writer per index.
- GPU sharding uses one device model and one environment per run. Launch processes of different hardware types in separate output directories. CUDA allocator limits can be set with `--memory-fraction`. That option does not reserve a GPU. The default inference batch is 32. Changing a batch size can change results near a tie.
- Normal runs save scores of chosen candidates, trajectories of terminal errors and compact statistics as applicable. `--detail` records full candidate scores, probe estimates and frames where available. Full-cohort detail can consume substantial disk and merge memory. Use a short range when examining individual decisions.

## Rebuilding the fitted components

The [audit profile](DISTRIBUTION.md#assemble-a-checkout) supplies all the project records used for fitting. Under `data/`, [the reconstruction code](../src/jepa_open/reconstruct.py) checks `pairs.npz`, `clips.npz`, `geometry.npz`, `signs.npz`, `anchors.npz`, `probe_inputs.npz` and the training-file digests in `pusht.json`. These fix the reference order, sampling, simulator seeds and coordinate conventions. The reconstruction writes its own fitted files. It can run without the distributed checkpoints.

Install the [live environment](ASSETS.md#two-environments) and obtain the upstream models and original training videos with `python scripts/assets.py --data` or the documented offline import. The commands below use CUDA. Use `--device cpu` for a CPU-only run.

```bash
python scripts/download.py --profile audit --check
python scripts/assets.py --check --data
python reproduce.py --mode reconstruct --device cuda --output outputs/rebuild
python reproduce.py --mode reconstruct --device cuda --output outputs/rebuild --resume
python scripts/check_weights.py --weights outputs/rebuild/fit
python reproduce.py --mode full --experiment single --weights outputs/rebuild/fit --output outputs/refit-j
```

Each fitted stage records its settings, diagnostics and file hashes in `fit.json`. Resume verifies completed stages. A partially completed stage starts over. The complete fit uses 1,024 pairs, 8,192 refinement clips, 2,048 probe images, 4,096 metric clips, 1,024 spatial anchors and 8,192 readout starts. The six heads use AdamW for 40 epochs. The simulator generates goal and candidate trajectories from seeds. Temporary calibration arrays exist only during fitting. Allow working space for them in addition to the permanent fitted weights.

`--quick` uses eight units per stage and four readout starts for two epochs. The code creates `fit-mini` and reopens the new files to evaluate eight scoring configurations on seed 99127001. This verifies the full data path at reduced width. The full evaluator rejects miniature fits. Use a new directory for a paper-sized run.

## Numerical interpretation

| Check | Acceptance rule |
|---|---|
| Archived action IDs | Exact index equality, including all five rounds where present |
| Formal paired means and intervals | Absolute tolerance 1e−8 and relative tolerance 2e−8 where unrounded numbers are provided |
| Adjusted p values | Absolute numerical floor 1e−300 and relative tolerance 2e−8 for the principal families |
| Five-vector score replay | 1e−4 absolute and 1e−6 relative tolerance, with exact choices |
| Fresh run against supplied rows | Exact choices or discrete flags and maximum terminal error difference ≤ 1e−4 in native units |
| Physical probe | ≤ 0.005 absolute with saved probe values. Compact output compares response components scaled by 1 plus their absolute reference values |
| V21 | Maximum absolute per-video MSE drift < 1e−4 |
| Head re-fit on stored 3D features | Maximum coefficient drift < 1e−10 and exact selected elite IDs |

The checker uses stated rounding tolerances for published rounded tables. A zero-variance paired sample is reported without a t interval. Live differences are recorded even without `--strict`. With `--strict`, a failed comparison produces a nonzero exit status. A reduced search or user-defined task has no direct paper comparator. For an independent refit, inspect new paired estimates, choice agreement and effect directions. A different library build, precision path or close score margin can alter decisions, and later closed-loop states depend on earlier choices.

The [original resource log](../results/diagnostics/S20-totals.csv) lists 360,448 J and 9,388,160 H trajectory forecasts, about 3.10 and 57.23 aggregate worker-hours respectively on the historical implementation. These are workload references. The portable row-by-row runner, CPU simulation, co-tenancy and hardware can substantially change elapsed time.
