# Model card

[Fitted weights on Hugging Face](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights) · [Installation](DISTRIBUTION.md#from-public-hub-revisions) · [Checksums](../configs/release/0.1.0-rc1/weights.sha256)

## Intended use

These fitted components attach alternative image encoders and task-specific readouts to one frozen DINO-WM PushT predictor. They target simulated relative actions, a 512-pixel square workspace, RGB frames resized to 224 × 224 and a 25-control forecast. They have no demonstrated real-robot safety, cross-domain performance or unique optimality. A new world model or a different reference order requires a compatible calibration.

## Inputs and interfaces

The order of a route is observation first and goal second. `VM` uses a ViT observation and a MobileNet goal. `D` is the reference-mapped native encoder. `raw` bypasses the reference map. The supplied networks stay in evaluation mode with gradients disabled. [model.py](../src/jepa_open/model.py) implements the runtime and [reconstruct.py](../src/jepa_open/reconstruct.py) implements fitting.

| Token | Frozen feature | Shape per frame |
|---|---|---|
| raw, D | DINOv2 ViT-S/14, 196-pixel encoder input | 196 × 384 patch features |
| M, M+ | MobileNet V3 Small through `features[:12]` in NHWC order | 4,704 scalars |
| V | ViT-B/16 patch tokens after the encoder, class token removed | 150,528 scalars |
| mean | Constant reference mean | 196 × 384 |

The interface uses 1,024 ordered image pairs and a centered reference space of dimension 1,023. The predictor receives 196 × 384 patch features, current pusher position and velocity, and groups of five two-dimensional controls. A rollout returns five future states for a 25-control bank. Both the observation and goal may use the corrected MobileNet interface. At decision time the scorer receives neither ground-truth block poses nor the realized outcomes of candidate actions.

The simulator uses scene geometry to construct some tests. For example, [Q2048](../src/jepa_open/bridge.py) builds four paths from the block layout. In matched-endpoint studies, goal and candidate paths are sampled separately conditional on a common terminal pusher position and velocity. The endpoint can carry information about the approach direction.

## Fitted checkpoints

All paths below are under [checkpoints](../checkpoints). The distribution checksum list covers the exact fitted files. PyTorch weights are read on the CPU with `weights_only=True`. NumPy inputs use object-free arrays.

| Files | Purpose | Calibration source |
|---|---|---|
| `basis.npz`, `geometry.npz` | Source mean, eigenbasis, shrinkage, reference factor and scale | 1,024 DINOv2 reference pairs |
| `M.npz`, `V.npz` | Centered ridge maps in the shared order | Same 1,024 pairs through the alternate encoders |
| `refinement.npz` | MobileNet projection basis Q and additive coefficients | Three teacher refreshes on 8,192 unlabeled eight-frame clips |
| `metric.npz` | Static whitening and shared action-response metric | 4,096 clips and fixed mismatched future controls |
| `probe.npz` | Linear diagnostic probe for physical responses and the viewer | 2,048 labeled training images |
| `grid.pt` | 14 × 14 spatial lift, 13 pose channels and 12 appearance channels | 1,024 simulated pose anchors |
| `pair_DM_roll.pt` | Separate five-dimensional R₀ | Predicted steps 5, 15 and 25 for D and M |
| `pair_DM_real3.pt` | Same architecture and labels | Observed steps 5, 15 and 25 for D and M |
| `pair_DM_plus.pt` | Separate recalibrated R₊ | Predicted steps 5, 15 and 25 for D and M+ |
| `pair_DM_last.pt`, `pair_DM_image.pt` | Endpoint ablations | Repeated forecast endpoint or observed endpoint |
| `DM_roll.pt` | Joint risk baseline | Predicted steps for D and M |

Each separate head has 174,538 trainable parameters beyond the fixed grid. The joint baseline has 89,767. See the [supervision ledger](../results/diagnostics/supervision.csv). Each five-dimensional fit uses a common bank of 8,192 initial block poses and 40,960 terminal block poses, plus the grid anchors. It uses no intermediate pose targets. The joint baseline uses terminal differences. The diagnostic probe runs after choice. Neither its decoded positions nor the simulator's outcome error feed the task readout.

## Task scores

The separate readout computes one five-vector per candidate and one for the goal relative to the current start. Its first three entries encode horizontal, vertical and angular displacement. The last two are log energy terms. For each channel add the two exponentiated energies after clipping their logs to [−6, 3]. For the angle, wrap the scaled displacement difference to [−π, π].

- The position score equals 30 times the square root of the squared planar displacement difference plus the positional energy.
- The orientation score in degrees equals the degree conversion of the square root of the squared wrapped angle plus 0.09 times the angular energy.
- The two costs have separate minima. The code returns the first minimum on ties. A new goal changes its target vector while preserving the candidate vectors for that start. A new physical start requires a new target vector.

The energy terms are fitted risk contributions. No probabilistic calibration claim is made. All separate readouts, including the observation-trained controls, use predicted states at deployment. Only the published reference score reads goal proprioception. [factor.py](../src/jepa_open/factor.py) defines the readout and [backward.py](../src/jepa_open/backward.py) defines the joint baseline.

## Matching and limitations

| Input map on both sides | Original readout R₀ | Recalibrated readout R₊ |
|---|---|---|
| Initial M | C | X |
| Corrected M+ | F | Y |

Changing the input at fixed R₀ can harm position control. With R₊ fixed, the measured X − Y gain was positive. The interaction and the net change C − Y are distinct comparisons. The latter remains unresolved. These results do not imply that any pair of refinements improves control jointly. A separate orientation confirmation and independent refitting variability remain open.

The large [3D interface weights](../legacy/fair/weights) and [earlier checkpoints](../legacy/README.md) use different coordinate systems or older objectives. Keep them separate from the primary deployment directory.
