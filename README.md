# World Models Beyond Native Encoders

*Guiding Perception and Task Readouts with Frozen Dynamics*

**Kaixiang Shu** · Independent Researcher

**[Interactive Demo](https://k-jayus.github.io/JEPA-Open/) · [Paper (arXiv:2612.42651)](https://arxiv.org/abs/2612.42651) · [PDF](https://arxiv.org/pdf/2612.42651) · [Data](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data) · [Weights](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights) · [BibTeX](#citation-and-license)**

[Offline demo](#interactive-demo) · [Run your own encoder](#bring-your-own-encoder) · [Quick start](#quick-start) · [Experiments](experiments/README.md) · [Reproduce](#four-reproduction-levels)

**Can a frozen world model support different visual encoders and task objectives?**

[JEPA Open](https://github.com/k-Jayus/JEPA-Open) lets different visual encoders share one frozen DINO-WM predictor. In PushT, you can switch between position and orientation goals or change the target while reusing the same forecasts. The effect of refining perception depends on how the readout is calibrated.

<picture>
  <source media="(max-width: 650px)" srcset="docs/media/overview-compact.svg">
  <img src="docs/media/overview.svg" alt="ViT-B and MobileNet map the observation and goal into shared coordinates. Frozen DINO-WM forecasts action plans. The readout selects a push for either position or orientation.">
</picture>

This repository includes the [result tables](results/reference), [offline demo](#interactive-demo) and [feature example](#quick-start). To reproduce the statistics on CPU, download the [per-start study records](https://huggingface.co/datasets/Kaixiangshu/JEPA-Open-Data) (296 MB). Fresh predictions also use [14 fitted components](https://huggingface.co/Kaixiangshu/JEPA-Open-Weights/tree/63a0d1919fbc909ceb928bd0ae9fd3c27fd00cf8/checkpoints) (1.05 GB) and [upstream inputs](docs/ASSETS.md). The [installer](docs/DISTRIBUTION.md#from-public-hub-revisions) selects the matching versions and verifies every file.

## One Forecast, Multiple Tasks

Both replays use the same start, goal, MobileNet inputs and **64 candidate forecasts**. Only the objective changes.

![The position objective selects push 43 and ends 6.63 pixels from the target. The orientation objective selects push 29 and ends 0.25 degrees from the target angle.](docs/media/tasks.gif)

Push **#43** finishes **6.63 px** from the target with a 30.96° angle error. Push **#29** aligns the angle to **0.25°** but misses the position by 75.92 px. The small white and orange dots mark the two origins used to measure distance.

Switching the task changed the selected action on **2,564 of 2,816 starts (91.05%)** under policy C in study J. A different action alone tells us little about accuracy. In a post-hoc analysis, 1,029 pairs of selected pushes traded better position for worse orientation. On **867 of those 1,029 starts (84.26%)**, each task picked the better push for its own objective.

We chose **J #246** for Figure 7A because it is one of just **10 starts** with both a strict trade-off and the lowest measured error for each task among all 64 candidates. [Selection details and Table S9](docs/media/README.md#illustrated-cases)

## One World Model, Multiple Encoders

Each route sees the same starting scene and goal. **MM** uses MobileNet for both. **VM** uses ViT-B for the observation and MobileNet for the goal. **MV** reverses them. Each runs its own action search with the same frozen predictor and the original DINO-WM score.

<picture>
  <source media="(max-width: 650px)" srcset="docs/media/encoders-compact.gif">
  <img src="docs/media/encoders.gif" alt="One PushT start replayed with native DINOv2, two MobileNet inputs, ViT-B with MobileNet and MobileNet with ViT-B. The four searches take different paths.">
</picture>

All four succeed on this example. Across [50 starts from 20 parent trajectories](results/reference/search.csv), Native succeeded **45/50** times, MM **43/50**, VM **44/50** and MV **37/50**. These O50 starts come from previously inspected validation videos. Native uses DINOv2 directly. Mapping DINOv2 at both ends (DD) gave **47/50**. Seven outcomes changed between Native and VM, so the close totals do not establish equivalence. DINOv2 supplied reference features during calibration. VM used only ViT-B and MobileNet to encode the two test images.

Swapping the roles of ViT-B and MobileNet (VM versus MV) changed **11 of 50 outcomes**. Nine starts succeeded only with VM and two only with MV. This is a descriptive comparison on the same 50 trials. The [nine encoder pairs](results/reference/transfer.csv) were tested in a separate fixed-candidate study.

## New Goals Without New Rollouts

With the observation and candidate actions fixed, the readout stores one five-dimensional vector per trajectory. A new goal needs only a new target vector and a fresh comparison against the 64 stored vectors.

![Changing the goal from the lower target to the upper target switches the selected push from 45 to 47. Both replays use the same observation and forecast bank.](docs/media/goals.gif)

Changing the target switched the position choice on [429 of 512 starts](results/reference/retarget.csv). Changing the observation encoder or moving to a new physical state requires new predictions. The animations show selected simulator replays. [See their seeds, controls and rendering instructions.](docs/media/README.md)

## How Frozen Dynamics Guide Both Ends

![Input refinement uses a one-step prediction residual. Output calibration uses predicted states at steps 5, 15 and 25 with measured simulator poses.](docs/media/guidance.svg)

- **To refine perception**, we fit a separate map from each encoder to shared reference coordinates. One-step prediction errors on unlabeled clips guide corrections to the MobileNet map while preserving reference pair means.
- **To calibrate the task readout**, we pair predictions at steps 5, 15 and 25 with the simulated starting and terminal poses. The five outputs describe planar displacement, rotation and two task-specific energy terms.

The visual backbones and world model stay frozen. The [model card](docs/MODEL_CARD.md) explains the fitted components, supervision and scoring rules.

## Key Results

| Experiment | Result |
|------------------------|--------------------------------------------------------------|
| [Perception refinement](results/verified/audit.json) · 2,048 layouts | With MobileNet at both ends (MM), refining only the goal map raised successful choices from **6,252 to 6,514** out of 8,192, a gain of **3.20 percentage points**. |
| [Closed-loop control](results/reference/formal.csv) · 3,072 starts | Calibrating on forecasts instead of three observed frames reduced mean position error from **15.06 to 12.49 px** over five decisions. The orientation difference was inconclusive. |

The four-way test (Q2048) checks whether both images contribute. A static two-image rule also solves all 8,192 cases. See [P2048](results/reference/physical.csv) for physical action responses and [L512](results/reference/search.csv) for the value of live visual feedback.

**The effect of refining perception depends on the readout.** On **1,536 new starts**, the same map change raised mean position error by 0.938 px with the original readout fixed (F − C, descriptive) and lowered it by 1.106 px with the recalibrated readout fixed (X − Y gain).

<picture>
  <source media="(max-width: 650px)" srcset="docs/media/matching-compact.svg">
  <img src="docs/media/matching.svg" alt="Mean errors for the initial and refined maps are 12.96 and 13.90 px with the original readout, then 14.33 and 13.22 px after recalibration. The matching interaction is positive and the net gain interval crosses zero.">
</picture>

The matching interaction (F − Y) − (C − X) was **+2.044 px** [+0.909, +3.178]. The 99% interval for X − Y was [+0.292, +1.919] px. The new pair's gain over the original pair (C − Y) was **−0.265 px** [−1.036, +0.506], leaving its overall advantage unresolved. Intervals account for [all five paired tests](results/reference/matching.csv). This confirmation covers position and one recalibration fit.

These results separate three questions. Does the update preserve the reference responses? Does the readout work with the updated map? Does replacing both improve control overall? The update preserves reference-pair means and its effect depends on the readout. The last question remains open.

## Interactive Demo

**[Try the online demo](https://k-jayus.github.io/JEPA-Open/)** to replay all 50 PushT trials, [inspect the seven that changed outcome](https://k-jayus.github.io/JEPA-Open/#seven) or [mix encoders](https://k-jayus.github.io/JEPA-Open/#mix-05-rm). To import a custom `replay.json`, open the [encoder panel](https://k-jayus.github.io/JEPA-Open/#encoder) and select **Your replay**. The file stays on your device. [Replay instructions](docs/ENCODERS.md#play-a-replay-file)

**Offline demo** · Open [demos/index.html](demos/index.html) from your local copy. The viewer plays eight built-in examples without Python or a GPU. Under **Task switch**, keep seed `91300246` and toggle **Position** and **Orientation** to inspect the scores behind the first animation.

[![Offline viewer with playback, the selected push, two final errors and scores for all 64 candidates.](docs/replay-preview.png)](demos/index.html)

The viewer includes two starts each for **Task switch**, **Encoders**, **Goal switch** and **Matching**. In **Matching**, hold the readout fixed and switch perception, then repeat with the other readout. The dashed orange trace in the viewer is a diagnostic probe applied after selection.

## Quick Start

Code version `0.1.0-rc1` · [Installation profiles](docs/DISTRIBUTION.md) · [Environment and inputs](docs/ASSETS.md)

### Try the code with no model downloads

From the project root on Linux with Python 3.10, check the files and map a small set of example features. This works with the GitHub files alone.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python scripts/export.py --check
python -m pip install -r requirements-verify.txt
python run_encoder.py --features examples/features.json
```

The last command saves reference coefficients under `outputs/encoders/features/quick/`. It does no simulation. To explore measured outcomes, open [demos/index.html](demos/index.html) locally.

### Verify the paper results on CPU

Continue in the same Python environment. The first command downloads the 42 study archives from Hugging Face and checks their SHA-256 values. It skips files that already match. You can also [install from a local copy](docs/DISTRIBUTION.md#from-local-files).

```bash
python scripts/download.py --profile audit
python reproduce.py --experiment matching --mode verify
```

This checks **40,960 decisions** across development and confirmation. Only the 1,536 confirmation starts enter the five paired tests. Compare `matching.contrasts.I` in the [combined audit](results/verified/audit.json) with `outputs/verify/matching.json`. Fresh predictions also need the [fitted weights](checkpoints/README.md) and [upstream inputs](docs/ASSETS.md).

## Four Reproduction Levels

Choose an [installation profile](docs/DISTRIBUTION.md#assemble-a-checkout) for the work you want to run. Higher profiles include the files from lower ones.

| Level | What you can reproduce | Minimum profile | Additional inputs |
|---|---|---|---|
| 1 · Audit | Recalculate the archived results, contrasts and diagnostics with `python scripts/accept.py`. | `audit` | NumPy and SciPy |
| 2 · Live example | Predict, select and simulate a push on one start per study with `--mode small`. | `core` | [Live environment and upstream models](docs/ASSETS.md) |
| 3 · Full cohort | Evaluate every registered start and compute paired tests with `--mode full`. | `core` | Same inputs as level 2 |
| 4 · Rebuild | Fit the reference, adapters, correction, probe, metrics, grid and six readouts with `--mode reconstruct`. | `audit` | Live environment, upstream models, original PushT training videos and seeded simulation |

Levels 2 and 3 use the [supplied fitted weights](checkpoints/README.md) by default. Level 4 reads the reference pairs, sampling records, anchors and coordinate conventions in the reproduction dataset and builds new weights. You can use the rebuilt weights for live runs with `--weights`.

<details>
<summary><strong>Run live prediction and simulation</strong></summary>

Continue in the same virtual environment. The `core` profile adds the primary weights and fetches any missing study records. These commands use the tested CUDA 12.8 PyTorch build. For CPU execution, install matching CPU wheels and pass `--device cpu`. See [environment and inputs](docs/ASSETS.md) for offline import, version locks and storage needs.

```bash
python scripts/download.py --profile core
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements.txt
python -m pip check
python scripts/assets.py
python scripts/assets.py --check
python reproduce.py --experiment single --mode small --strict
python reproduce.py --mode small --experiment matching --strict
```

Inspect `outputs/small/matching/rows/00000.json`. Only the search example reduces the proposal budget in `small` mode. For one start at full budget, use `--mode full --count 1`.

</details>

<details>
<summary><strong>Run a full cohort or resume an interrupted evaluation</strong></summary>

A complete feedback evaluation can take many GPU hours. The first command runs a two-start check that includes the illustrated task switch. Subsets carry `complete_paper_cohort=false` and produce no cohort inference.

```bash
python reproduce.py --mode full --experiment single --start 245 --count 2 --strict --output outputs/check
python reproduce.py --mode full --experiment matching --output outputs/confirmation
python reproduce.py --mode full --experiment matching --output outputs/confirmation --resume
```

Use separate output roots when changing weights, environments or protocols. [Run management](docs/RUNNING.md) covers GPU shards, merging, resume and numerical tolerances.

</details>

<details>
<summary><strong>Rebuild the fitted components from original inputs</strong></summary>

Start with `audit` or higher and the [live dependencies](docs/ASSETS.md#two-environments). The [rebuild guide](docs/RUNNING.md#rebuilding-the-fitted-components) lists the input files and explains how to resume. The miniature fit exercises every stage and loads the resulting heads on an unseen simulator start. It uses a seven-dimensional reference for testing. The paper-sized fit uses 1,023 dimensions.

```bash
python scripts/download.py --profile audit --check
python scripts/assets.py --data
python reproduce.py --mode reconstruct --quick --output outputs/rebuild-test
python reproduce.py --mode reconstruct --output outputs/rebuilt
python reproduce.py --mode full --experiment matching --weights outputs/rebuilt/fit --output outputs/refitted-run
```

An independent refit can yield different results. See the [reconstruction checks](docs/ACCEPTANCE.md) for the tested stages and sizes.

</details>

<details>
<summary><strong>Validate an exported copy</strong></summary>

```bash
python scripts/export.py --check
python scripts/accept.py
# After installing live dependencies and importing all upstream inputs
python scripts/accept.py --all-examples --reconstruct --device cuda
```

The last command also needs `core` or `all` for the live examples. It checks all 11 live examples, full-budget subsets, resume, a custom experiment, shard merging and a miniature rebuild. The [acceptance report](docs/ACCEPTANCE.md) records the exact scope.

</details>

## Bring Your Own Encoder

Can your encoder guide a push with the same frozen DINO-WM? Provide a local Python class with an `encode(images)` method. The [encoder runner](run_encoder.py) fits an input map on 1,024 shared image pairs. Try it on the observation, the goal or both. The encoder and predictor stay frozen.

After [live setup](docs/ASSETS.md) in a core or complete copy, try the [ResNet-50 example](examples/resnet50.py) from the project root. The commands use the exported `JEPA_ASSETS` directory or fall back to `.external`.

~~~bash
python scripts/assets.py --only world data R50
python run_encoder.py --encoder examples/resnet50.py --checkpoint "${JEPA_ASSETS:-$PWD/.external}/resnet50-11ad3fa6.pth" --mode planning
~~~

Inspect the two task choices, measured errors and 25-step simulation paths under `outputs/encoders/resnet50/planning/`. To reproduce the four ResNet-50 and MobileNet pairings on 16 starts, follow the [matrix example](docs/ENCODERS.md#mix-resnet-50-and-mobilenet). [See the interface and replay format](docs/ENCODERS.md) for the feature-only CPU example, the full 50-case search and a [single-case replay](examples/resnet50-case18.json). In the [encoder panel](https://k-jayus.github.io/JEPA-Open/#encoder), select **Your replay** to load your result. The ResNet-50 example is exploratory and separate from the registered paper studies.

## Custom Experiments

Copy the [configuration template](configs/custom_experiment.yaml) once, then edit `outputs/configs/my_experiment.yaml`. This keeps the original template intact for release checks and later data or weight downloads.

```bash
mkdir -p outputs/configs
cp -n configs/custom_experiment.yaml outputs/configs/my_experiment.yaml
```

After [live setup](docs/ASSETS.md) with `core` or `all`, run the copy from the project root.

```bash
python run.py --config outputs/configs/my_experiment.yaml
```

With the template settings, four policies share two forecast banks. Results go to `outputs/custom/my_experiment/` by default. Use a fresh `--output` directory after changing a completed run. The [extension guide](docs/EXTENDING.md) includes a Python example and a second configuration for closed-loop matching.

## Documentation

- [Experiment index](experiments/README.md) and [machine-readable registry](experiments/manifest.json) map the paper to protocols, seeds, commands and expected results.
- [Model card](docs/MODEL_CARD.md) and [data card](docs/DATA_CARD.md) describe the weights, supervision, inputs and sample overlap.
- [Reference tables](results/reference) and [verified results](results/verified) provide the original estimates and the independent calculations.
- [Historical studies](legacy/README.md) include earlier baselines, negative results and the supplementary 3D replay and readout fits.
- [Distribution guide](docs/DISTRIBUTION.md) explains the audit, core and complete copies. [Figure sources](docs/media/README.md) explain how to reproduce the visual examples.

## Citation and License

**Kaixiang Shu** (2026). *World Models Beyond Native Encoders: Guiding Perception and Task Readouts with Frozen Dynamics*. [arXiv:2612.42651](https://arxiv.org/abs/2612.42651) · [Official BibTeX](https://arxiv.org/bibtex/2612.42651)

```bibtex
@misc{shu2026worldmodelsnativeencoders,
      title={World Models Beyond Native Encoders: Guiding Perception and Task Readouts with Frozen Dynamics},
      author={Kaixiang Shu},
      year={2026},
      eprint={2612.42651},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.42651},
}
```

Please also cite the upstream models and datasets used in your evaluation.

The core and complete copies include the fitted adapters and readouts. Obtain upstream networks and PushT videos separately using the [input guide](docs/ASSETS.md).

The [MIT License](LICENSE) covers the author's code, documentation and fitted interface weights. The original study records, figures and visualizations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [attribution and third-party terms](NOTICE.md) for the scope and [CITATION.cff](CITATION.cff) for software metadata.
