# Which experiment supports which claim?

Choose an ID in the table and use it in [reproduce.py](../reproduce.py). Each ID supports `verify`, `small` and `full`. The fourth level rebuilds the shared fitted components once for all primary studies. The [machine-readable registry](manifest.json) records exact paths, seed ranges, policy sets and expected estimates. Figure and table numbers follow the manuscript. Archived filenames retain their original numbering.

```bash
python reproduce.py --experiment single --mode verify
python reproduce.py --experiment single --mode small --strict
python reproduce.py --experiment single --mode full --output outputs/paper
python reproduce.py --mode reconstruct --output outputs/fit-from-data
```

## Main experiments

| Paper location | ID | Independent units and overlap | Primary question | Evidence to inspect |
|---|---|---|---|---|
| §4.1 · Fig. 4 · S6 | `search` | 50 starts from 20 parent trajectories, 41 must-move | Can the same predictor plan with different observation and goal encoders? | [O50](../results/reference/search.csv). Native 45, DD 47, MM 43, VV 40, VM 44, MV 37 successes |
| §4.1, §4.5 · Figs. 4, 8 · S6 (Fig. S2), S10 (Fig. S13) | `feedback` | L512, first seed 66400000 | Does live visual feedback matter? | [Feedback counts](../results/reference/search.csv). Native 306 versus 57 repeated. MM 206 versus 69 repeated |
| §4.2, §4.5 · Fig. 5B · S7 (Fig. S4), S10 (Fig. S11B) | `physical` | 2,048 mirror groups, first seed 66100000 | Does the model recover physical action responses? | [P2048](../results/reference/physical.csv). Origin recovery 59.121% raw, 43.685% M, 49.256% V |
| §4.3, §4.4 · Figs. 6, 7 · S8, S9 | `response` | 2,048 MM starts, first seed 83920000 | What changes when the same head sees predictions during calibration? | [M2048](../results/reference/response.csv). R₀ yields 10.986 px and 6.612° on the respective tasks |
| §4.3, §4.4 · Figs. 6, 7 · S8, S9 | `vit` | 1,024 independent VV starts, first seed 84130000 | Do the comparisons transfer to ViT? | [12 VV tests](../results/reference/vit.csv). R₀ yields 10.624 px and 5.889° |
| §4.4 · Fig. 7 · S9 | `transfer` | First 512 M2048 starts | Can each encoder occupy either role? | [Nine routes](../results/reference/transfer.csv), observation first. VM position error rises from 11.162 to 19.150 px on task swap |
| §4.4 · Fig. 7 · S9 | `retarget` | Same 512 starts, two targets each | Can the same candidate bank serve a new goal? | [Goal swap](../results/reference/retarget.csv). Position penalty 15.051 px and angle penalty 6.955° for the separate readout |
| §4.5, §4.1 · Fig. 8C · S6 (Fig. S1B), S10 | `refinement` | Q2048, first seed 65351000 | Which input role benefits in four-way choice? | [Recalculated totals](../results/verified/audit.json). 6,252 MM successes, 6,514 goal only, 6,314 observation only and 6,437 both, out of 8,192 |
| §4.3, §4.6 · Figs. 6, 9 · S8, S11 | `single` | J, 2,816 starts, first seed 91300000 | Do the perceptual and functional changes help under common candidates? | [Formal contrasts](../results/reference/formal.csv). B − C gains 1.935 px and 1.229° |
| §4.3, §4.6 · Figs. 6, 9 · S8, S11 | `closed` | H, 3,072 starts, first seed 91400000 | Which effects persist over five decisions? | [Formal contrasts](../results/reference/formal.csv). B − C gains 2.567 px. Its 0.126° gain remains unresolved |
| §4.6 · Fig. 9 · S11.1 (Table S15, Fig. S17) | `matching` | 1,536 independent confirmation starts, first seed 95200000 | Does the effect of input refinement depend on readout calibration? | [Five tests](../results/reference/matching.csv). Positive interaction, unresolved matched-pair upgrade |

For Q2048, Fig. 8C reports the adjusted contrasts, Fig. S1B compares four-way choices across layouts, and §S10 separates the effects of refining each input.

For the MM and VV readouts, §S3.8 defines the planned comparisons. Table S7 in §S8 indexes the two MM families (20 and 14 tests) and the independent VV family (12 tests).

## How to interpret the policies

| Observation and goal | Static whitening | Observed three-frame calibration | Forecast calibration |
|---|---|---|---|
| M | A | B | C |
| M+ | D | E | F |

J also tests O with only the observation corrected and T with only the goal corrected. G is the shared action metric, K the repeated forecast endpoint head and R the joint baseline. H includes all three controls for the first 256 starts. Its remaining 2,816 starts include A through F and the two published-score controls P0 and P+. Readouts for both tasks count as distinct policies. There are 19 choices per J start and either 17 or 12 policies per H round.

The 22 J and 22 H paired contrasts form one two-sided Bonferroni family of 44. Positive values represent a decrease in error for the second condition. C − F is the effect of switching the perception map with R₀ fixed. It is negative for H position. E − F and B − C compare calibration at a fixed perception map. (E − F) − (B − C) tests whether that comparison changes after perception refinement. A single positive contrast does not establish all three effects.

Matching uses a different four-cell design. C and F reuse R₀. X and Y use R₊. C and X use M. F and Y use M+. The interaction (F − Y) − (C − X) and the matched-pair upgrade C − Y address separate questions. The development sample begins at seed 95100000. It contains 256 starts with both tasks and is audited separately from the position-only confirmation. Use [paired.csv](../results/diagnostics/paired.csv) for the individual confirmation rows.

## Supplementary and historical analyses

| Location | Command | Starting point and scope |
|---|---|---|
| S5, S11 | `python scripts/diagnostics.py` | Recreate J five-vector decisions, normalized squared identity, rank and conflict scores, H round summaries, block and published success, and exploratory intervals |
| S6, S7, S10 | `python scripts/check_weights.py` | Check the source basis, centered map span, nullspace projection and joint re-indexing numerically using the full-size weights |
| S7 | `python scripts/reference_scaling.py --strict` | Re-encode 21 raw validation videos at 64, 256, 512 and 1,024 reference pairs, using five ordered subsets for the smaller dictionaries |
| S6–S12 | `python reproduce.py --experiment historical --mode verify` | Recompute the earlier test families, calibration comparisons and frozen third-party 3D results from archived records |
| S12.1, S12.2 | `python scripts/reach.py` | Fit seven 3D readouts and five shuffled controls on archived coefficients. Recompute 1,792 layout/fit rows and 6,912 elite sets, then measure stored physical trajectories |

The online reruns use the principal deployment conditions. The additional 51-role L512 and 65-role Q2048 archives, intermediate refinement rounds, old kernel controls and exploratory variants remain available for CPU replay. Full historical 3D planning and some exploratory screens remain outside the live runner. The [historical archive](../legacy/README.md) identifies the additional records kept solely for reproducibility.

## Where to look after a run

- `outputs/verify/all.json` contains an entry for each study and a separate historical object. A single-study audit uses its own filename.
- `outputs/full/<study>/summary.json` reports the actual sample size, validation results, outcomes and available full-cohort tests. J, H, VV and matching have explicit formal families in live summaries. Historical intervals are calculated by the CPU path.
- `outputs/small/<study>/rows/*.json` includes selected controls and scores. Frame images accompany studies that render selected trajectories. Physical and refinement trials have their own compact layouts.
- [results/diagnostics](../results/diagnostics) contains additional descriptive outputs, forecast counts, design power and supervision budgets. These columns have no effect on the 44 primary comparisons.
