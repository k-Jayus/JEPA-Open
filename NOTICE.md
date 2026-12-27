# Attribution and licensing

**JEPA Open · Kaixiang Shu, Independent Researcher** · [Citation](CITATION.cff)

Copyright © 2026 Kaixiang Shu. The [MIT License](LICENSE) covers the author's software, documentation and fitted interface weights, including the original maps, corrections and readouts distributed with this project. For licensing purposes, the software includes those fitted parameters. The original study records, result tables, figures and replay visualizations are available under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). For these materials, credit Kaixiang Shu, identify the work and version, link the license and indicate any changes.

This grant applies only to the author's contributions. Benchmark inputs and images, third-party software, models, data and any third-party elements in a visualization retain their separate terms. Keep the applicable original notices with redistributed material.

## Third-party code

| Component | Source version | Local use and modifications | Upstream notice |
|---|---|---|---|
| DINO-WM | [gaoyuezhou/dino_wm at 0a9492f](https://github.com/gaoyuezhou/dino_wm/tree/0a9492fa12044b852ae9e001cc74604b79c8bb0c) | Predictor, proprioception and action embeddings, world-model rollout, and PushT environment. Imports were made local, the attention mask follows the model device and unused simulator paths were removed. | [MIT](src/jepa_open/_vendor/LICENSE-DINO-WM) |
| DINOv2 | [facebookresearch/dinov2 at 7764ea0](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) | Inference subset with local package imports and explicit model loading. | [Apache 2.0](src/jepa_open/_vendor/LICENSE-DINOv2) |

Original notices and copyright lines are retained with the corresponding files. Runtime dependencies, including TorchVision, Gym and the physics and rendering libraries, are installed separately.

## External weights and benchmark inputs

The [DINO-WM upstream distribution](https://huggingface.co/datasets/gaoyuezhou/dino_wm), [DINOv2](https://github.com/facebookresearch/dinov2) and [TorchVision](https://github.com/pytorch/vision) supply the frozen models and PushT recordings. Download or import these from their upstream providers under the terms applicable to each resource. [Input instructions](docs/ASSETS.md) and [hashes](configs/assets.json) specify the versions used. This export excludes the pretrained networks and original video archive. It includes small fixed evaluation inputs, annotations, numerical predictions and simulated trajectories described in the [data card](docs/DATA_CARD.md).

The supplemental 3D evidence was obtained with Meta FAIR DINO-WM and JEPA-WM checkpoints. The recorded SHA-256 prefixes are `eab6e241f732db986f98ad22` for `mw.pt` and `c3297772c7af4e84c28bd0c0` for `jepa_mw.pt`. Neither checkpoint is required by the offline reproduction. The fitted adapters are covered separately above. See also the [TorchVision model terms](https://github.com/pytorch/vision#pre-trained-model-license) for optional encoder weights.
