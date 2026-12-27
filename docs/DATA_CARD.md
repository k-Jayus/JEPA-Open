# Data card

The [reproduction dataset](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data) supplies 25 primary archives under `data/` and 17 historical archives under `legacy/`. The [audit profile](DISTRIBUTION.md#assemble-a-checkout) checks all 42 against the [versioned checksums](../configs/release/0.1.0-rc1/data.sha256). Result tables, diagnostics and upstream checksum manifests remain with the code.

## Scope and layout

PushT uses a planar simulator. Measurements of the pusher and T-shaped object are in a 512 × 512 physical frame. Images are RGB uint8, typically 224 × 224. A saved physical state has seven entries in the order pusher x, pusher y, block origin x, block origin y, block angle in radians, pusher x velocity and pusher y velocity. Candidate and round indices in arrays are zero-based. Success in the released task requires the joint pusher and origin position norm below 20 px and absolute wrapped orientation error below 20°. The block-only criterion tests the block-origin norm and wrapped angle separately.

The evidence includes recorded scores, decisions and simulator outputs. The model receives the observation, pusher proprioception, candidate controls and allowed goal inputs. [live.py](../src/jepa_open/live.py) evaluates policies before [compare.py](../src/jepa_open/compare.py) reads their archived results. Historical O50 starts use a fixed input manifest with original images and sampler state. The alternative goals in the retargeting test and the wrong-image O50 controls are deliberate interventions.

## Splits and supervision

| Source | Units | Release files under `data/` | Exposure |
|---|---:|---|---|
| Reference selection | 1,024 pairs | `pairs.npz`, `signs.npz` | Training video and frame IDs, RGB digests and coordinate sign conventions |
| Input refinement | 8,192 clips | `clips.npz` | Eight frames, observed proprioception and actions per group |
| Response metric | 4,096 clips | `geometry.npz` | Unlabeled controls and a permutation for mismatched futures |
| Physical probe | 2,048 images | `probe_inputs.npz` | Labeled states from training videos, used for interpretation |
| Grid | 1,024 anchors | `anchors.npz` | Simulator seeds and regenerated block poses |
| Five-vector readouts | 8,192 starts | `calibration_example` in [reconstruct.py](../src/jepa_open/reconstruct.py) | Seeds 83,730,000–83,738,191, one independent goal and four candidate outcomes per start |
| Reference scaling | 21 validation videos | `validation.json`, `kernels.npz` | Separate evaluation using five subset orders and training Gram matrices |
| Historical search | 50 starts | `targets.npz`, `wrong.npz` | Original inputs, parent IDs, wrong-image controls, sampler state and matching targets |

The reference pairs, refinement clips, response-metric clips and probe images come from the upstream training split. The seven groups in Supplementary Table S2 have disjoint parent videos. Distinct videos can start from the same physical state.

The spatial grid uses 1,024 simulated anchors. The trajectory and goal branches use 8,192 simulated starts with initial and terminal block-pose supervision. The 8,192 video clips used for perceptual refinement are a separate sample and require no block-pose labels.

O50 uses 50 starts from 20 previously inspected validation videos. All 20 videos belong to V21. The encoder grid and goal-switching analyses reuse the first 512 M2048 starts. Each pair of analyses therefore shares observations. The 1,536-start position confirmation excludes all 256 development starts. The [study registry](../experiments/manifest.json) lists seed ranges.

## Row-level evidence

Compressed NumPy arrays are stored per study. The first dimension is the independent unit except where the array represents a policy or metadata list. Load them with `np.load(path, allow_pickle=False)`.

| File | Key content |
|---|---|
| `search.npz`, `feedback.npz` | O50 physical endpoints, parent clusters and must-move flags. L512 per-round states, choices and success masks |
| `physical.npz` | Mirror pairs, two action orders, realized positions, pose probe values for control steps 5 and 25 |
| `response.npz`, `vit.npz` | One 64 × 2 error table per start and candidate indices per method and task |
| `transfer.npz`, `retarget.npz` | Ordered route choices, task swaps, two-target scores and physical errors |
| `refinement.npz` | Four plans and four observation/goal combinations per layout, costs, selected plans, endpoints and success masks |
| `J.npz`, `J_replay.npz`, `J_vectors.npz` | Formal errors and indices, all 19 score rows per start, positions of every endpoint, candidate and goal vectors for seven separate heads |
| `H.npz`, `H_replay_17.npz`, `H_replay_12.npz` | Every five-step decision, archived scores, goal and actual round endpoints. The first 256 starts include five additional control policies |
| `development.npz`, `matching.npz` | Candidate vectors, target vectors, scores, actions and realized 25-step states. The development bank has eight policies and confirmation has four |

The independent matching sample has axes `[1536, 4, 5, 64, 5]` for the candidate vectors, in C, F, X, Y order. The four policies can visit different states. Only shared start IDs define the paired sample. Independent outcomes are never created by treating the 64 candidates, five rounds or four policies as separate starts.

## Reading a result without loading a model

```python
import numpy as np

with np.load("data/matching.npz", allow_pickle=False) as data:
    final = data["state"][:, :, -1, 2:4]
    target = data["goal"][:, None, 2:4]
    c, f, x, y = np.linalg.norm(final.astype(float) - target, axis=-1).T
    print("Mean interaction in px", ((f - y) - (c - x)).mean())
    print("Mean C minus Y in px", (c - y).mean())
```

Use `reproduce.py --mode verify` for statistical inference, action checks and historical protocols. The [reference tables](../results/reference) are inputs to the audit. [Verified results](../results/verified) are outputs and acceptance evidence. [Diagnostics](../results/diagnostics) include exploratory analyses and execution metadata with their original identifiers.

## Provenance boundaries

Only the O50 input slice, selected response values and derived evidence are included. Full upstream recordings, model downloads, training-time feature stores, forecast caches and private launch logs are outside the distribution. The [historical package](../legacy/README.md) documents the archived features needed for the separate 3D reproduction. See [NOTICE.md](../NOTICE.md) before redistributing the data.
