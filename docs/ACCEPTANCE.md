# Release candidate acceptance

The original paper checks below predate the [custom encoder runner](ENCODERS.md). Its separate tests cover feature-only calculations, plugin loading, policy isolation, simulation replay fields and the [full-budget ResNet-50 replay](../examples/resnet50-case18.json). This selected case checks the software and provides no registered cohort estimate.

## Current offline checks · 0.1.0-rc1

The 36 tests comprise 21 original checks, 7 encoder tests and 8 tests for release integrity, assembly and the illustrated comparisons. Skips reflect available dependencies and fitted files. The offline checks recalculate the archived analyses and use no fresh model inference.

| Profile and environment | Passed | Skipped |
|---|---:|---:|
| Complete or core, live dependencies installed | 36 | 0 |
| Audit, live dependencies installed | 35 | 1 |
| Audit, NumPy and SciPy only | 25 | 11 |

## Original paper checks

The acceptance target is an independently runnable package with an offline reproduction of the complete archived analysis, fresh inference on representative starts, full-budget subsets, and tested reconstruction code. This is a software and evidence check. The cost of regenerating entire live cohorts and every full-size fit is outside the recorded runs.

| Check | Result | Evidence |
|---|---|---|
| Minimal CPU environment | All 11 primary audits and the historical families passed with NumPy and SciPy alone | [Recalculated results](../results/verified/audit.json) |
| Independent installation | Python 3.10.4 virtual environment, package metadata consistent, independent project copy, cleared Python import path and separate home and assets | [Live checks](../results/verified/acceptance-live.json) |
| Unit and integration tests | 21 passed in the original run, including 13 CPU-only checks. The current suite adds 7 encoder and 8 release tests for 36 total | [Tests](../tests) |
| Official asset import | Checked the five original downloads staged offline, 73 frozen tensors and 15,387 dataset members | [Input manifest](../configs/assets.json) |
| Formal decisions | 53,504 J and 190,720 H choices agree exactly with archived scores and physical endpoints | [J/H estimates](../results/reference/formal.csv) |
| Matching | Recomputed every development and confirmation action from five-vectors, 40,960 agreements and zero disagreements. Confirmation used 1,536 positions | [Five tests](../results/reference/matching.csv) |
| Complete report path | Passed archived rows through the live summary code and rechecked all 44 J/H, 5 matching and 12 VV contrasts | [Aggregation tests](../tests/test_reporting.py) |
| S5 and diagnostic checks | 39,424 J decisions regenerated from five-vectors, maximum normalized squared margin residual 5.33 × 10⁻¹⁵, 177 derived analysis rows plus the round checks | [Diagnostics](../results/verified/diagnostics.json) |
| Historical statistics | 54 earlier bootstrap comparisons, 13 gated tests, 20 and 14 MM tests, reference scaling and compact panels passed | [Historical scope](../legacy/README.md) |
| 3D evidence | Re-fitted 12 maps from saved coefficients, checked 1,792 layout/fit rows and 6,912 sets of ten elites from saved planner endpoints, then remeasured recorded outcomes | [3D replay](../results/verified/reach.json) |
| Fresh numerical examples | Ran all 11 studies. Ten comparable examples agreed on all 297 choices and 36 Q success flags. Maximum drift over 384 physical-probe values was 0.000183 | [Per-study receipts](../results/verified/live-examples.json) |
| Search | Reduced example completed with 11 conditions. An additional full-budget VM search used 30 × 300 proposals on original index 0 and matched the archived success and terminal errors | [Search receipt](../results/verified/live-examples.json) |
| Full-budget execution | Matching index 0 passed, resume preserved the completed row, J indices 245 and 246 were split, recombined and checked on 38 selections | [Combined receipt](../results/verified/acceptance-live.json) |
| Configurable runner | Four policies requested exactly two forecast banks at seed 99128001. A separate Python scoring example requested one bank for two objectives | [Extension guide](EXTENDING.md) |
| V21 | Re-encoded all 21 original validation videos. Maximum absolute per-video MSE difference 2.15 × 10⁻⁵, below 10⁻⁴ | [Validation measurements](../results/verified/reference-scaling.json) |
| Standalone viewer | Eight freshly computed cases, 184 stored action checks. Local Chromium exercised 144 selectable round/condition states at each of 1360 × 990 and 390 × 844, including playback and narrow screens | [Demo](../demos/index.html) and [browser test](../scripts/check_demo.py) |

The fresh CUDA tests used one NVIDIA GeForce RTX 3090 and capped PyTorch's allocator at 24% for the representative runs. The [combined 14-step receipt](../results/verified/acceptance-live.json) covers all 11 examples, the two bounded full runs, the configurable experiment, resume and miniature reconstruction on an independent complete export. Each of the eleven example summaries also matched the earlier isolated run. The software and checkpoint digests in the [per-study record](../results/verified/live-examples.json) identify the tested files. [Offline receipts](../results/verified/acceptance-offline.json) cover all three distribution profiles. The audit and full copies passed in a NumPy and SciPy environment, with the eight simulation-dependent tests skipped there. The live environment ran all 21 tests.

## Reconstruction evidence

| Stage | Rebuilt from original inputs in this check | Comparison |
|---|---|---|
| Shared dictionary and M/V maps | All 1,024 video pairs | All stored numerical arrays equal element for element |
| Diagnostic probe | All 2,048 images | Relative coefficient error 3.80 × 10⁻⁷ |
| Spatial projection | All 1,024 simulated anchors | Relative grid difference 1.52 × 10⁻¹³, identical bias |
| Refinement | Three updates on 32 clips at full coordinate width | Solver and conservation checks passed |
| Metric | 16 clips at full coordinate width | Valid positive trace and finite outputs |
| Readouts | Six heads on 32 starts for two epochs at full width | Fit and serialization passed |
| Complete miniature rebuild | CPU and CUDA, seven reference coordinates, eight units for each preliminary stage and four final starts | Reloaded and evaluated all six heads plus both metrics at fresh seed 99127001 |

The shipped fitted correction has relative nullspace leakage 1.46 × 10⁻⁷. See [geometry](../results/verified/geometry.json), [full-width stage diagnostics](../results/verified/rebuilt-stages.json), [array differences](../results/verified/rebuild-comparison.json), [CPU miniature](../results/verified/mini-fit-cpu.json) and [GPU miniature](../results/verified/mini-fit-gpu.json). The reference input transform is performed on the CPU before transferring the normalized tensor to the encoder. The basis comparison is sensitive to that order.

## Repeat the checks

Run these from an [assembled local distribution](DISTRIBUTION.md) with the offline records in place. The first two require no external assets. The remaining commands require the [live setup](ASSETS.md). To test the viewer, optionally install Playwright 1.51.0 and Chromium in a separate environment, or pass an installed executable to `--chromium`.

```bash
python scripts/export.py --check
python scripts/accept.py
python scripts/assets.py --check --data
python scripts/accept.py --all-examples --reconstruct --device cuda
python scripts/reference_scaling.py --device cuda --strict
python scripts/check_demo.py
```

## Remaining scope and interpretation

- The release tests use local copies and simulated Hub responses to check the requested profiles, [pinned Hub paths](DISTRIBUTION.md#from-public-hub-revisions), rejection of changed files and preservation of existing files. Tests of third-party assets used local upstream files.
- The historical record covers whole cohorts. New runs cover the listed fresh examples and bounded full-budget subsets. A new end-to-end H3072, J2816, matching1536 and the other complete live cohorts have not been executed as part of this packaging check.
- No new paper-sized 8,192-clip correction, 4,096-clip metric or 8,192-start 40-epoch head training was performed. A new fit can differ from the shipped one. The confirmation estimates condition on a single deployed fit.
- The original supplemental FAIR 3D rendering, world-model prediction and MuJoCo simulation are outside this replay. The recorded starting point for each analysis is shown above.
- Gym emitted its maintenance warning. Some physics trials emitted Shapely warnings while computing the environment's polygon reward. The controller ignores that reward. The tested state, selection and endpoint comparisons passed. Other platforms, GPU generations and library versions can change close decisions.
- The matching interaction supports dependence on the readout. The C − Y comparison is unresolved. No assertion of universal improvement, uniqueness or independent orientation confirmation follows from the software checks.
