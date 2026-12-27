# Reproducing the README figures

The [overview](overview.svg), [compact overview](overview-compact.svg) and [guidance diagram](guidance.svg) are editable schematics. The overview uses an example ViT-B / MobileNet route. The three animations show physical simulator states from selected examples. Their traces follow the pusher. Numbers below each scene are terminal block-origin and orientation errors, even during playback. The dashed orange T represents the goal. The camera uses one crop and scale per comparison.

## Illustrated cases

| Replay | Study and zero-based index | Selection and evidence |
|---|---|---|
| [Task switch](tasks.gif) | `single` 246, seed 91300246 | The position and orientation objectives disagree at this start. [`J.npz`](../DATA_CARD.md#row-level-evidence) stores the two MM choices for policy C, #43 and #29. This is also the first **Task switch** in the [viewer](../../demos/index.html). |
| [Encoders](encoders.gif) | `search` 20, seed 1981 | A large block displacement with four successful searches. The [physical controls](search-20.json) are the four selected 25-step commands, in observation / goal order. `raw` denotes the native route. Replay uses the [original inputs in `targets.npz`](../DATA_CARD.md#splits-and-supervision) and checks the [O50 endpoints in `search.npz`](../DATA_CARD.md#row-level-evidence). The success criterion also considers the pusher position. |
| [New goals](goals.gif) | `retarget` 77, seed 83920077 | The two targets are visibly separated. The position minima for the separate readout are #45 and #47. [Retargeting records in `retarget.npz`](../DATA_CARD.md#row-level-evidence) supply the costs, choices and second-goal errors. [Response records in `response.npz`](../DATA_CARD.md#row-level-evidence) supply the first-goal errors. This example is separate from the two viewer starts. |

For policy C in [study J](../../experiments/README.md), Table S9 partitions 2,816 starts into 252 identical choices, 42 physical ties, 1,493 pairs where one trajectory dominates the other, and 1,029 strict trade-offs. Among the trade-offs, 867 favor the intended tasks and 162 reverse them. This post-hoc fraction is conditional on the selected pair. It does not measure overall success.

For Figure 7A we also compared each selected error with the minimum of its column in `J_replay.npz`, allowing ties. Both choices reach their respective minima on 55 starts. Only 10 of these, including #246, also have a strict position–orientation trade-off. The 64 candidates define the comparison set.

Each replay contains a reset state and 25 subsequent physical states. The script holds the first and last frames for readability. The two fixed-choice illustrations use 64 commands per start. The encoder comparison uses the original continuous action search. These selected examples illustrate behaviors. Use the [study index](../../experiments/README.md) for population estimates.

The [matching plot](matching.svg) uses the [verified means and intervals](../../results/verified/audit.json) for 1,536 confirmation starts. Circles denote the initial map and squares denote the refined map. Gains compare paired terminal position errors. The second panel shows three of [five tests](../../results/reference/matching.csv) with 99% individual intervals for 95% family coverage. The vertical marks show zero gain.

## Regenerate the data figures on CPU

Use the [simulation dependencies](../ASSETS.md), DejaVu Sans and FFmpeg with the `librsvg` decoder, `palettegen` and `paletteuse`. The renderer was tested with FFmpeg 4.4.2. From the project root run

```bash
python scripts/build_readme.py --output outputs/readme
```

[The renderer](../../scripts/build_readme.py) checks the original search image and terminal states, plus both position and angle errors for each fixed-choice replay. It writes the three replays and the matching plot outside the supplied figures, including narrow layouts for [encoders](encoders-compact.gif) and [matching](matching-compact.svg). No pretrained models, network access or GPU are needed. Rendering differences between fonts or FFmpeg versions can change the output bytes.

## Repeat the predictions

With the [live inputs and fitted components](../ASSETS.md), use these commands to rerun action selection. The full search uses 30 rounds of 300 candidates per policy. Its small-mode example has a reduced budget.

```bash
python reproduce.py --experiment single --mode small --start 246 --count 1 --strict --output outputs/illustrations
python reproduce.py --experiment retarget --mode small --start 77 --count 1 --strict --output outputs/illustrations
python reproduce.py --experiment search --mode full --start 20 --count 1 --detail --output outputs/illustrations
```

The viewer has its own sample list. To rebuild its data with live inference, run `python scripts/build_demo.py --output outputs/examples.js`. Place the result beside copies of `index.html`, `lab.js` and `lab.css` from [demos](../../demos) and open that HTML file locally.
