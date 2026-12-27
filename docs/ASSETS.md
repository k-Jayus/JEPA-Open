# Installation and upstream inputs

Start with the [matching JEPA Open files](DISTRIBUTION.md). Use `audit` or higher for offline verification or [rebuilding](RUNNING.md#rebuilding-the-fitted-components). Rebuilding also uses upstream models, original training videos and a live simulator. Live examples and full cohorts normally use the fitted weights in `core` or `all`. You can also supply your own complete rebuild with `--weights`. The commands on this page acquire only third-party inputs.

## Two environments

The archived tests were executed on Linux x86-64 with Python 3.10.4. Create a new virtual environment from the distribution root. Use a working directory with read access to the release and write access to a separate output directory.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-verify.txt
python scripts/accept.py
```

The CPU audit uses only NumPy 1.26.4 and SciPy 1.15.3. The browser demo needs no Python environment. Install the following packages to run the simulator, evaluate frozen models or fit new adapters.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements-lock.txt
python -m pip check
```

[requirements-lock.txt](../requirements-lock.txt) records the tested CUDA build and transitive versions. [requirements.txt](../requirements.txt) pins the direct dependencies without forcing a CUDA build. A CPU-only alternative is to install the same PyTorch versions using `--index-url https://download.pytorch.org/whl/cpu`, followed by `python -m pip install -r requirements.txt`. Use the latter path if you install different device-specific wheels. The CPU-wheel combination was not separately tested. The CPU smoke test used the tested CUDA build with CUDA hidden.

Use the pinned Gym 0.23.1, PyMunk 6.8.0, Pygame 2.5.2 and OpenCV 4.6.0.66 when comparing exact actions. The underlying environment emits a Gym maintenance notice. The supplied driver selects the dummy SDL video backend for headless operation. On systems without graphical libraries, the OpenCV wheel may require the system OpenGL runtime. Leave xFormers disabled. The encoder wrapper selects the unaccelerated attention implementation for consistency.

## What to acquire

All external input identifiers, lengths and SHA-256 digests are in [configs/assets.json](../configs/assets.json). The download tool only writes to the selected external directory. It supports offline import with the original filenames. Allow about 1.4 GB for the four original network downloads, plus 2.8 GB for the optional video archive. The installed files occupy about 0.5 GiB for inference or 2.5 GiB including data. Allow additional space during extraction, fitting and storage of generated runs.

| Key | Original filename | Used for |
|---|---|---|
| world | [outputs.zip](https://huggingface.co/datasets/gaoyuezhou/dino_wm/resolve/main/checkpoints/outputs.zip) | Frozen PushT predictor and the proprioception and action modules |
| D | [dinov2_vits14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | Native DINOv2 ViT-S/14, source of the shared patch basis |
| M | [mobilenet_v3_small-047dcff4.pth](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) | MobileNet V3 Small features |
| V | [vit_b_16-c867db91.pth](https://download.pytorch.org/models/vit_b_16-c867db91.pth) | ViT-B/16 patch features |
| R50 | [resnet50-11ad3fa6.pth](https://download.pytorch.org/models/resnet50-11ad3fa6.pth) | Optional [user encoder example](ENCODERS.md). Add it explicitly with `python scripts/assets.py --only R50` |
| data | [pusht_noise.zip](https://huggingface.co/datasets/gaoyuezhou/dino_wm/resolve/main/datasets/pusht_noise.zip) | Reference fitting, unlabeled clips, probe and validation videos |

For a typical online setup, the first command imports only models, and the second adds training and validation inputs. The third command reads the installed files and checks them offline.

```bash
export JEPA_ASSETS="$HOME/jepa-open-inputs"
python scripts/assets.py
python scripts/assets.py --data
python scripts/assets.py --check --data
```

For an offline machine, place the original files in one directory and replace the download commands with the following. Set `JEPA_ASSETS` in every new shell or supply `--assets PATH` to the runner. If unset, the directory defaults to `.external` under the project root. The optional ResNet-50 plugin takes its own `--checkpoint` path. The [encoder examples](ENCODERS.md#fit-a-real-interface) use the same directory for that file and the other inputs. If you set `--destination` or `--assets` manually, point `--checkpoint` to the ResNet-50 file in the matching directory.

```bash
python scripts/assets.py --from-dir /path/to/original/files --data
python scripts/assets.py --check --data
```

To run only the M-based comparison on a smaller installation, use `python scripts/assets.py --only world M` followed by `python reproduce.py --experiment matching --mode small --strict`. The combined live acceptance command checks all four upstream model files. `--check` never fetches missing files. A mismatched file stops the import. Keep the original receipt and use a new destination if a download changes.

## Matching the paper's frozen model

The original PushT member is `outputs/pusht/checkpoints/model_latest.pth` with SHA-256 prefix `e909f0cec958fc0b49a79f2e`. The converter checks the source archive, the selected member, all tensor names, dtypes, dimensions and byte digests. It uses PyTorch's weights-only loader and inert placeholders for the original container classes. Its output `DW-P.pt` contains the predictor, action encoder and proprioceptive encoder.

The paper logged the original local serialization under `97a35b8bd910bc795f4df3f3`. New PyTorch files can have different archive metadata. The acceptance check compares tensor contents to the pinned manifest. The independent offline conversion passed that check and the action comparisons. Reuse the same imported files for all shards of one run, as the run receipt also fingerprints the serialization.

The data import checks 15,363 training members and 24 validation members against [training digests](../data/pusht.json) and [validation digests](../data/validation.json). The loader also checks decoded reference pixels for the 1,024 pairs. Calibration reads the registered frame indices. Full videos, upstream checkpoints, original training caches and absolute paths to research machines are omitted from the export.

The local acceptance used original upstream files staged offline. HTTP availability, future host changes and installation on other driver stacks remain unverified.
