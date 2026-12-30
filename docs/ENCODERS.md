# Bring your own encoder

[Run a local encoder](../run_encoder.py) on the observation, the goal, or both. Only the new input map is fitted. The frozen predictor, shared DINOv2 basis, action sampling, task readout and simulator come from JEPA Open. Each encoder needs features that retain task-relevant spatial information. Successful calibration alone says little about control performance.

## Try the math on CPU

Skip this step if you already ran the [README quick start](../README.md#quick-start). The calculation is the same. To run both, the command below uses a separate output folder. Install the [audit requirements](../requirements-verify.txt) and run the [tiny feature example](../examples/features.json) from the project root.

```bash
python run_encoder.py --features examples/features.json --output outputs/encoders/features/guide
```

JSON and NPZ files accept real numeric `pairs` of shape `[N, 2, D]` and `query` of shape `[D]` or `[B, D]`. Use at least two distinct pair means. This solves the centered ridge system with penalty 0.01 and saves coefficients `h[B,N]` in `outputs/encoders/features/guide/coordinates.npz` here or `outputs/encoders/features/quick/coordinates.npz` in the README. Your pair indices define these coefficients. This calculation needs no pretrained models, videos or simulator and produces no control score.

## Fit a real interface

Use a `core` or `all` copy with the [live environment](ASSETS.md). The [example](../examples/resnet50.py) takes layer2 activations of frozen TorchVision ResNet-50 with ImageNet-1K V2 weights. Average pooling leaves 512 channels on a 7 × 7 grid. The example verifies the weight digest before loading it. Run from the project root. If you use a custom asset directory, export `JEPA_ASSETS` in each shell before running the commands. Otherwise the downloader and examples use `.external`.

```bash
python scripts/assets.py --only world data R50 M
python scripts/assets.py --only world data R50 M --check
python run_encoder.py --encoder examples/resnet50.py \
  --checkpoint "${JEPA_ASSETS:-$PWD/.external}/resnet50-11ad3fa6.pth" --mode quick
```

The runner verifies the decoded pixels of 1,024 ordered training pairs. It computes the feature mean for each pair, fits a centered local ridge map and keeps the original DINOv2 reference geometry. No new block-pose labels are needed for this step. The official training videos are required for the first fit. The `M` asset is only needed for runs that include MobileNet.

The default output directory is `outputs/encoders/<filename stem>/<mode>/`. For this fit, `outputs/encoders/resnet50/quick/adapter.npz` holds the feature mean, local map and compatibility checks. `coordinates.npz` contains `h[100,1024]` and `code[100,1023]` for the 50 observation images followed by the 50 goal images. These 100 queries do not enter the fit. The original checkpoints remain unchanged.

The public plugin example uses ResNet-50. Its [case 18 replay](../examples/resnet50-case18.json) illustrates the interface on one selected start. It is outside the paper's registered encoder comparisons and gives no estimate of success over 50 cases.

## Use your own Python file

Only load trusted local files. Importing a Python file executes its code on your machine. The plugin receives a copy of a batch of RGB images as a NumPy `uint8` array with shape `[B,224,224,3]`. Return one floating NumPy array or torch tensor with shape `[B,...]`. The runner flattens the non-batch axes. They must keep the same shape across calls, including batches of one. A plain class works. Here is a minimal spatial averaging example to check the interface.

```python
class MyEncoder:
    name = "RGB grid"

    def encode(self, images):
        pixels = images.astype("float32") / 255
        return pixels.reshape(len(images), 14, 16, 14, 16, 3).mean((2, 4))
```

Save the example as `my_encoder.py` and run `python run_encoder.py --encoder my_encoder.py`. For a trained network, put the input normalization and feature selection inside `encode`. If you pass `--checkpoint FILE`, the runner calls `MyEncoder(checkpoint=Path(...))`. Otherwise it calls `MyEncoder()`. A `torch.nn.Module` is moved to the selected device, set to evaluation mode and frozen. For plain classes you manage any internal model. Disable random augmentation, avoid features that depend on other images in the batch and use a fixed spatial grid for variable-sized tokens.

Use `--map FILE` to reuse a fit. The runner checks the plugin and explicit checkpoint digests, reference order, basis, geometry, feature width and a synthetic image probe. Keep any other plugin dependencies versioned alongside your code. Refit after changing weights or preprocessing. The existing MobileNet correction applies only to its own input map.

## Measure control

The following commands reuse the fitted example. The matrix run writes `outputs/encoders/resnet50/matrix/replay.json`, separate from the README’s single-start `outputs/encoders/resnet50/planning/` run. Omit `--map` for a one-command fit and evaluation. Optional `--device cpu`, `--device cuda:0`, `--encoder-batch 16`, `--batch 24` and `--memory-fraction 0.18` control resources. Large CNN grids and patch tensors can require significant memory for a feature-dimension by 1,024 map.

```bash
# Bash array of common arguments
model=(--encoder examples/resnet50.py --checkpoint "${JEPA_ASSETS:-$PWD/.external}/resnet50-11ad3fa6.pth"
       --map outputs/encoders/resnet50/quick/adapter.npz)

python run_encoder.py "${model[@]}" --mode planning --matrix --seed 99136000 --count 16 --batch 16 \
  --output outputs/encoders/resnet50/matrix
python run_encoder.py "${model[@]}" --mode preview --start 18 --count 2
python run_encoder.py "${model[@]}" --mode challenge --start 18 --count 1 --output outputs/case18
```

| Mode | What runs | What to read |
|---|---|---|
| `planning` | 64 fixed 25-control candidates per start. Both five-dimensional task scores share one forecast bank per observation encoder. All candidates run in simulation. | Use `position_px` for the position policy and `angle_deg` for the angle policy. They measure block errors. |
| `preview` | 2 CEM rounds of 32 proposals, 4 elites. Defaults to one case. | Viewer integration and budget checks only. |
| `challenge` | Original CEM draws, 30 rounds of 300 proposals, 30 elites, published visual and proprioceptive loss, one execution of 25 controls. | Joint success on the selected cases. Only all 50 cases at this budget match the demo protocol. |

Planning seeds start at 99136000. Use `--seed` to change that base. `--matrix` runs user/user, MobileNet/user, user/MobileNet and MobileNet/MobileNet on the same inputs. The first encoder reads the observation, the second reads the goal. Without the matrix, `--observation user --goal V` changes only the goal to ViT-B/16. Either input can use `user`, `M`, `V`, `raw` (native DINOv2) or `D` (mapped DINOv2). At least one must be `user`. Acquire any optional model through `scripts/assets.py --only`.

Search uses zero-based case indices 0 through 49 with fixed seeds. Set `--start` and `--count` for a subset. Running `python run_encoder.py "${model[@]}" --mode challenge --output outputs/encoders/resnet50/challenge-50` evaluates all 50 cases, or 450,000 proposed trajectories. This can take hours. Use a new `--output` for a different experiment, or repeat an interrupted planning or search command with `--resume`. Existing rows are checked against the recorded source, model, settings and row digests. These exploratory runs stay separate from registered paper cohorts.

## Mix ResNet-50 and MobileNet

To reproduce the viewer’s four combinations, use the core weights and live dependencies. Start at the project root. This is the standalone command shown on the website. It fits a new ResNet-50 map and writes to `outputs/resnet-matrix/`. If you just ran the [matrix command above](#measure-control), you can open that replay directly. When repeating any completed run, choose a fresh `--output` directory to keep earlier results.

```bash
python scripts/assets.py --only world data R50 M
python run_encoder.py --encoder examples/resnet50.py --checkpoint "${JEPA_ASSETS:-$PWD/.external}/resnet50-11ad3fa6.pth" --mode planning --matrix --seed 99136000 --count 16 --batch 16 --output outputs/resnet-matrix
```

Open the [encoder panel](https://k-jayus.github.io/JEPA-Open/#encoder), select **Your replay** and [load the file](#play-a-replay-file) from `outputs/resnet-matrix/replay.json`. At each start all four combinations use the same goal and 64 candidate controls. Changing the observation encoder changes the forecasts. Within each pairing both tasks use the same forecasts and one frozen, pose-supervised readout.

**Mean errors over 16 exploratory starts.** Each cell reports the T-block position error and the shortest angular error for the move picked under that priority. Bold values mark the requested metric.

| Observation → goal | Position priority | Orientation priority |
|---|---:|---:|
| ResNet-50 → ResNet-50 | **10.27 px** · 11.04° | 13.26 px · **3.48°** |
| ResNet-50 → MobileNet | **11.68 px** · 12.99° | 16.48 px · **6.94°** |
| MobileNet → ResNet-50 | **10.53 px** · 9.88° | 14.83 px · **5.84°** |
| MobileNet → MobileNet | **9.44 px** · 11.37° | 14.57 px · **5.87°** |

To check the table, open `summary.json` in the run directory. The terminal prints only the priority metric. Each entry in `outcomes` includes both `position_px` and `angle_deg`. For ResNet-50 → MobileNet, compare `outcomes["UM.position"]` with `outcomes["UM.angle"]`. For individual starts, see `rows/`. For example, `rows/00005.json` stores the chosen move and candidate scores under `result.policies` and the 64 simulated endpoints under `result.endpoints`.

Uniform choice averages **24.80 px and 13.60°** over the same 16 starts, averaging the 64 simulated endpoints at each start. In all four pairings, prioritizing position lowered mean position error and prioritizing orientation lowered mean angular error. These directions held after dropping any one start, including #05. This is a descriptive check on a small exploratory set. The [paper’s nine-route study](../results/reference/transfer.csv) uses 512 different starts. The 50-trial challenge has its own search budget and joint success criterion.

Swapping ResNet-50 and MobileNet between observation and goal changed the position pick on 15/16 starts and the orientation pick on 13/16. Both changed on **12/16**, and at least one changed on every start. All 128 picks had a unique minimum model score. A different move can end at the same block pose, as on #14. The counts describe decisions, independent of whether the errors improved.

We selected **#05** after inspecting all 16 starts. Only here does the position choice have lower position error and the orientation choice have lower angular error in all four pairings. With ResNet-50 at the start and MobileNet at the goal, move #00 gives 10.56 px and 39.77°, while #16 gives 25.32 px and 13.35°. At #03 the orientation choice wins on both measures for that same pairing. Changing the task need not improve its physical outcome.

## Play a replay file

Use the [interactive website](https://k-jayus.github.io/JEPA-Open/) or its standalone HTML copy for file import. The [offline demo bundled with this repository](../demos/index.html) plays eight built-in examples only.

1. Open the [encoder panel](https://k-jayus.github.io/JEPA-Open/#encoder) and select **Your replay**. From the homepage, choose **Mix encoders → Your replay**.
2. Drop `replay.json` into the panel or choose **Open replay.json**. Try the [case 18 example](../examples/resnet50-case18.json) without running a model, or use `outputs/resnet-matrix/replay.json` from the four-pair run above.
3. For a matrix file, choose a start–goal pairing and a trial. The browser reads the file locally, without uploading it. Closing the panel clears the imported data.

The viewer accepts one JSON file up to 16 MiB. Links such as `#mix-05-rm` share a built-in trial and pairing only. They never include an imported file.

## Connect a viewer

Each completed planning or search run writes `replay.json` beside `run.json`, `rows/`, `frames/` and `summary.json`. The sample contains one full-budget physical rollout from case 18. The file contains no executable viewer code.

| Field | Meaning |
|---|---|
| `schema` | `jepa-open.encoder-replay.v1` |
| `panel`, `mode`, `count`, `indices`, `seeds` | `search` for a preview or challenge, `fixed` for planning. Index arrays map local rows to original case IDs. |
| `parent`, `offset`, `goal` | Search source trajectory and frame offset, plus the five target coordinates. Fixed banks carry goals and seeds only. |
| `runs.user` | Search route with `pair`, `path`, `err`, `block_px`, `ok` and `n`. Planning routes use keys such as `user.position` and `MM.angle`. |
| `path[i][t]` | 26 states per trial, from the physical reset through 25 controls. Each holds pusher x/y, block x/y in pixels and orientation in radians. |
| `err[i]`, `block_px[i]` | Joint Euclidean error over both x/y pairs and the shortest angle error in degrees, plus a separate scalar for block-only distance. |
| `ok[i]`, `n` | Joint success requires both unrounded errors strictly below 20. `n` counts successes. `count` is the trial count. |
| `complete_challenge` | True only for a full-budget search with all 50 case IDs in order. This describes coverage of a custom run. |

Use `indices[i]` to select the matching camera images. For example, the sample has `indices[0] = 18`. Check the case ID, parent, offset, goal and initial path state against the viewer’s case table. A subset can be played independently. Keep previews, fixed banks and subsets out of any 50-case comparison. Treat labels as plain text and validate array dimensions, finite values and the search budget on import.
