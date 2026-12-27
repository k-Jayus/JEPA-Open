# Designing a new experiment

To plug in a new visual backbone, start with [Bring your own encoder](ENCODERS.md). The YAML runner below selects existing interfaces. Only the dedicated local Python runner loads encoder code.

Use [run.py](../run.py) for exploratory comparisons. It reads a fixed schema with `yaml.safe_load`, rejects unknown policy fields and records the resolved policies. Registered paper experiments in [protocols.py](../src/jepa_open/protocols.py) are independent of this file. A custom row has no paper comparator or automatic confirmatory test.

## Change the policy mix

Work from the project root after [live setup](ASSETS.md) with `core` or `all`. The two templates in `configs/` are part of the release checksums. Copy them once, then change the copies in `outputs/configs/`. This directory stays outside the release inventory and Git. The copy commands preserve existing edits.

```bash
mkdir -p outputs/configs
cp -n configs/custom_experiment.yaml outputs/configs/my_experiment.yaml
cp -n configs/custom_matching.yaml outputs/configs/my_matching.yaml

python run.py --config outputs/configs/my_experiment.yaml --detail
python run.py --config outputs/configs/my_matching.yaml --detail
```

By default, `run.py` uses the file stem for the output directory, here `outputs/custom/my_experiment/` and `outputs/custom/my_matching/`. If you ran the quick example from the README, add `--output outputs/custom/my_experiment_detail` to the first run above.

With the template settings the first example has one new start, four policies and two distinct observation inputs. The position and angle policies reuse their predictions. The switched goal also reuses its candidate vectors. The corrected observation requires a separate forecast bank. The second example replays a fresh 2 × 2 comparison with five replanning decisions.

```yaml
scenario: fixed
seeds: [99128001]
policies:
  - {name: baseline, observation: M, goal: M, readout: roll, task: position}
  - {name: angle, observation: M, goal: M, readout: roll, task: angle}
  - {name: other_goal, observation: M, goal: V, readout: roll, task: position, second: true}
  - {name: corrected, observation: M+, goal: M+, readout: plus, task: position}
```

| Parameter | Accepted values or rule |
|---|---|
| `scenario` | `fixed` uses the conditional 64-command bank. `rolling` predicts 25 controls per round. `feedback` shrinks the horizon and uses `published` |
| `seeds` | Unique nonnegative integers below 2³². Use a new block outside the ranges in the [registry](../experiments/manifest.json) |
| `name` | Unique 1–48 character ASCII policy ID using letters, digits, underscore, dot, plus or hyphen |
| `observation`, `goal` | `raw`, `D`, `M`, `M+`, `V` or `mean`. Each defaults to M |
| `readout` | `roll`, `real3`, `plus`, `last`, `image`, `joint`, `published`, `static` or `action`. Default is `roll` |
| `task` | `position` or `angle`. A shared score ignores the task selector and both errors are recorded |
| `second` | Use the second independent matched-pusher goal, fixed banks only |
| `repeat` | Reuse the first RGB image while updating proprioception in a feedback experiment |

Use a distinct `--output` after changing the configuration. Detailed rows contain scores, selected indices, trajectories and five-dimensional diagnostics for the separate readouts. Run metadata includes the package, device, weights and policy definitions. Keep exploratory outputs out of `results/reference`.

## Six replaceable components

The [runtime](../src/jepa_open/model.py) exposes a concrete `System` object. Its cached properties can be overridden in a subclass or supplied on one instance for a local experiment. The configuration file selects known combinations. New Python implementations should use a separate driver and explicit versioned code.

| Component | Entry point | Contract to preserve |
|---|---|---|
| Frozen encoder | `Encoder` and `System.encoder` | Map RGB uint8 to compatible features, with evaluation mode and frozen weights |
| Reference map | `Reference` and `System.encode` | Return an `ImageCode` with patch tensor [B,196,384] and coefficient tensor [B,1023] in the same reference order |
| Frozen predictor | `Predictor` and `System.forecast` | Receive current patches, observed body and action sequences. Return a `Forecast` with trajectory [1,K,5,1023] at the full horizon |
| Input refinement | `Refinement` and `System.refine` | Transform centered visual features and the original code. Preserve the reference span if claiming the nullspace guarantee |
| Functional readout | `System.head`, [Separate](../src/jepa_open/factor.py) and [Backward](../src/jepa_open/backward.py) | Separate candidates [B,K,5] from targets [B,1,5] for reuse. The joint baseline scores a candidate–goal pair together |
| Task score | `Scores.apply` and `System.score` | Return one cost per action plus diagnostics. Keep post-action physical labels outside selection |

## Example of an alternative score in Python

For a diagnostic on the mean displacement alone, implement a score that uses the existing readout and ignores its two energy contributions. Run from the project root with `PYTHONPATH=src` and the live dependencies installed.

```python
import torch
from jepa_open.live import run_trial
from jepa_open.model import Scores, System, configure
from jepa_open.protocols import Policy


class MeanOnly(Scores):
    @staticmethod
    def apply(head, candidates, goal, task):
        values = head.select(candidates, goal)
        axis = {"position": 0, "angle": 1}[task]
        return values["mean_only"][0, :, axis], values["offset"][0]


system = System(configure("auto"))
system.scoring = MeanOnly()
policies = [Policy("position"), Policy("angle", task="angle")]
with torch.inference_mode():
    row = run_trial(system, "single", 0, custom=policies, seed=99131000, quick=True)
print(row["forecast_banks"], row["policies"])
```

This example should request one forecast bank and two task selections. It has no registered paper result. When adding a new backbone, fit its reference map on the same ordered training pairs. Replace the input transform and the local ridge matrix together. When changing the physical time base, retrain or revalidate any readout that assumes step 5, 15 and 25 features. Keep the baseline and experimental branches on the same control budget.
