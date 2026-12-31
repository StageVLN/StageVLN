# StageVLN: Spatial and Trajectory Auxiliary Guidance for Efficient Vision-Language Navigation

[Project page](https://stagevln.github.io/) · [Paper (arXiv:2610.05664)](https://arxiv.org/abs/2610.05664)

Anh Dao\*, Quan-Dung Pham\*, Le Danh Vinh\*, The Anh Nguyen, Nguyen Viet Tri Pham, Yiyu Chen, Pham Tuyen Le, Van-Truong Nguyen, Quan Nguyen

VinMotion, Inc. · University of Southern California  (\* equal contribution)

> **Status:** this release contains the evaluation code only. The model weights are not available yet, so the
> evaluation cannot be run end to end until they are released.

StageVLN trains a Qwen3.5-4B RGB–language navigation policy with two kinds of auxiliary guidance:
multi-level geometric representation distillation from a frozen geometry teacher (VGGT-Ω), and
trajectory objectives that predict the relative heading to past views and the progress along the
expert route. The teacher, the alignment projectors and the auxiliary heads are used only during
training. At inference StageVLN is a plain vision-language model that reads the instruction and a
short history of single-camera RGB frames: no panorama, odometry, depth or geometry encoder.

This repository contains the code to evaluate StageVLN on R2R-CE and RxR-CE. The model weights are
not released yet. The training code is not part of this release.

## Results

Validation-unseen results of StageVLN (Table I of the paper, shown at full precision):

| Benchmark | Episodes | NE ↓ | OS ↑ | SR ↑ | SPL ↑ | nDTW ↑ |
|---|---:|---:|---:|---:|---:|---:|
| R2R-CE | 1,839 | 5.17 | 64.71 | 56.28 | 51.37 | – |
| RxR-CE (English) | 3,570 of 3,669 ¹ | 5.65 | 72.66 | 54.26 | 42.81 | 58.32 |

¹ See [RxR-CE: episodes with an unreachable goal](#rxr-ce-episodes-with-an-unreachable-goal).

## 1. Installation

The environment follows [JanusVLN](https://github.com/MIV-XJTU/JanusVLN#️-installation), with Python 3.10
because Transformers 5 requires it. The prebuilt Habitat-Sim 0.2.4 Conda package exists only for Python 3.9, so
Habitat-Sim is built from source in headless mode. This needs Linux x86-64, a C++ compiler
(GCC 11 or 12) and the EGL/OpenGL headers from Habitat-Sim's
[build instructions](https://github.com/facebookresearch/habitat-sim/blob/v0.2.4/BUILD_FROM_SOURCE.md)
(Ubuntu: `sudo apt-get install build-essential libjpeg-dev libglm-dev libgl1-mesa-dev libegl1-mesa-dev mesa-utils xorg-dev freeglut3-dev`).

```bash
git clone https://github.com/StageVLN/StageVLN.git
cd StageVLN
conda create -n stagevln python=3.10 -y && conda activate stagevln

pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# Habitat-Sim 0.2.4 (headless, from source) and Habitat-Lab 0.2.4
pip install "setuptools<70" wheel "cmake>=3.14,<4" ninja
git clone --branch v0.2.4 --recurse-submodules https://github.com/facebookresearch/habitat-sim.git
pip install -r habitat-sim/requirements.txt -c requirements.txt
cd habitat-sim && python setup.py install --headless --no-bullet && cd ..
git clone --branch v0.2.4 https://github.com/facebookresearch/habitat-lab.git
pip install -e habitat-lab/habitat-lab -c requirements.txt

pip install flash-attn==2.8.3 --no-build-isolation
```

Tested versions: Python 3.10, PyTorch 2.8.0 (CUDA 12.8), Transformers 5.3.0,
FlashAttention 2.8.3 and Habitat-Sim / Habitat-Lab 0.2.4; `requirements.txt` pins the other
packages. One evaluation process needs one GPU with BF16 support
and about 12 GB of free memory.

## 2. Data

Prepare the data following [JanusVLN](https://github.com/MIV-XJTU/JanusVLN#-data-preparation). Evaluation needs only
the Matterport3D scenes and the val-unseen episodes of R2R-CE and RxR-CE, in the same layout:

```text
data
├── scene_datasets
│   └── mp3d/<scene_id>/<scene_id>.{glb,navmesh}
└── datasets
    ├── r2r/val_unseen/val_unseen.json.gz                                    # R2R_VLNCE_v1-3_preprocessed
    └── rxr/val_unseen/{val_unseen_guide.json.gz,val_unseen_guide_gt.json.gz}  # RxR_VLNCE_v0
```

If you already have a JanusVLN `data/` folder, link it with `ln -s /path/to/JanusVLN/data data`.
The episode files used for the paper have these SHA-256 checksums:

| File | SHA-256 |
|---|---|
| `r2r/val_unseen/val_unseen.json.gz` | `1767a407e2c8a011fbb7abece76cd64c5b39ff9fa0e9e340ebdce5a490d167c3` |
| `rxr/val_unseen/val_unseen_guide.json.gz` | `93abddce58e8232867a8738daa8107eb82953693a9d5e70779d1eb00386b222a` |
| `rxr/val_unseen/val_unseen_guide_gt.json.gz` | `bdfbb624132501bf297eb0ea16a99e38682668ba5e9ce1554ca5cdcde6b65a0d` |

## 3. Model

The StageVLN checkpoint is not released yet. It is a standard `Qwen3_5ForConditionalGeneration` model
(BF16, about 10 GB) that loads with Transformers alone, without custom code. The evaluation script reads it from
`checkpoints/StageVLN`; set `MODEL_PATH` to use another directory.

## 4. Evaluation

```bash
# R2R-CE val-unseen on all visible GPUs (one model replica per GPU)
BENCHMARK=r2r bash scripts/eval.sh

# RxR-CE val-unseen on 4 GPUs
BENCHMARK=rxr NPROC_PER_NODE=4 bash scripts/eval.sh

# Quick check: two episodes of one scene on one GPU
BENCHMARK=r2r NPROC_PER_NODE=1 OUTPUT_PATH=results/smoke \
  bash scripts/eval.sh --scene_ids zsNo4HB9uLZ --max_episodes_per_scene 2
```

Results are written to `results/stagevln_<benchmark>_val_unseen/`:

- `result.json`: one JSON line per episode (`success`, `spl`, `os`, `ne`, `ndtw` for RxR-CE,
  `steps`, the instruction, and memory and timing statistics);
- `metrics.json`: the summary, also printed at the end of the run.

Running the same command again resumes an interrupted evaluation: finished episodes are skipped.
Use a new `OUTPUT_PATH` for a fresh run. To recompute the metrics at any time:

```bash
python print_metrics.py results/stagevln_rxr_val_unseen/result.json --by-language
```

Set `SAVE_VIDEO=1` to render top-down videos for a random 20% of the episodes, and
`VLN_EVAL_DEBUG=1` to print the raw model output at every step.

### Protocol

The settings follow the paper and are fixed by `config/vln_r2r.yaml`, `config/vln_rxr.yaml` and
the defaults of `src/evaluation.py`:

- 640×480 RGB observations; horizontal FOV 79° (R2R-CE) or 90° (RxR-CE);
- actions: `MOVE_FORWARD` 0.25 m, `TURN_LEFT` / `TURN_RIGHT` 15°, `STOP`;
- the model sees the instruction, the current frame and up to 8 historical frames sampled
  uniformly over the whole trajectory;
- greedy decoding; output that is not a valid action is treated as `STOP`;
- `STOP` is forced after 400 steps;
- success: stopping within 3 m of the goal; RxR-CE uses the English (`en-US`, `en-IN`) guide
  instructions.

Repeated runs on the same machine give identical trajectories. Across GPU models or library versions,
BF16 rounding can occasionally change an action and hence a few individual episodes, so expect
small differences from the numbers above rather than an exact match.

### RxR-CE: episodes with an unreachable goal

In 99 of the 3,669 English RxR-CE val-unseen episodes, all in scene `oLBMNvg9in8`, the goal cannot
be reached from the start position on the Habitat navmesh. The geodesic distance is infinite, and
Habitat reports NE = ∞ and SPL = NaN for every agent. As in the paper, `print_metrics.py` excludes
these episodes and reports how many it skipped; the RxR-CE numbers above are over the remaining
3,570 episodes. With `--count-unscorable-as-failure` they are kept as failures instead. StageVLN
then obtains OS 70.70, SR 52.79, SPL 41.66 and nDTW 58.33 on all 3,669 episodes (NE 5.65 over the
episodes with a finite NE).

## Troubleshooting

- **`torch.cuda.is_available()` is False**: check `nvidia-smi` and that the CUDA 12.8 build of PyTorch
  (`2.8.0+cu128`) is installed.
- **Habitat-Sim build fails with GCC 13**: install GCC 12 and rerun the build with `CC=gcc-12 CXX=g++-12`.
- **`No module named habitat_sim._ext` or `magnum`**: Habitat-Sim was not built for the active Python 3.10
  interpreter; rebuild it inside the `stagevln` environment.
- **EGL / `WindowlessEglApplication` errors**: run on a machine whose NVIDIA driver provides EGL, with the
  headless build (`--headless`).
- **`Invalid cross-device link` while installing FlashAttention**: pip's cache and temporary directories are on
  different file systems; add `--no-cache-dir` to the FlashAttention command.
- **`flash_attn` import error or undefined symbol**: FlashAttention does not match the installed PyTorch or CUDA;
  reinstall it (see the [FlashAttention installation notes](https://github.com/Dao-AILab/flash-attention#installation-and-features)).
- **Qwen3.5 unknown to Transformers**: Transformers must be 5.3.0; reinstall `requirements.txt` if another package
  changed it.
- **`No episodes found` or missing scene**: check the paths in section 2. `scenes_dir` points to
  `data/scene_datasets` (not `mp3d/`), because the episode files already contain the `mp3d/` prefix.

## Citation

```bibtex
@article{dao2026stagevln,
  title={StageVLN: Spatial and Trajectory Auxiliary Guidance for Efficient Vision-Language Navigation},
  author={Dao, Anh and Pham, Quan-Dung and Vinh, Le Danh and Nguyen, The Anh and Pham, Nguyen Viet Tri and Chen, Yiyu and Le, Pham Tuyen and Nguyen, Van-Truong and Nguyen, Quan},
  journal={arXiv preprint arXiv:2610.05664},
  year={2026}
}
```

## Acknowledgements

This code builds on [Habitat](https://github.com/facebookresearch/habitat-lab),
[VLN-CE](https://github.com/jacobkrantz/VLN-CE) (benchmark measures and the RxR-CE loader),
and [JanusVLN](https://github.com/MIV-XJTU/JanusVLN) (navigation prompt, R2R-CE configuration and evaluation
protocol).
The model is fine-tuned from [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), and
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega) serves as the training-time geometry teacher.

## License

The code is released under the [Apache License 2.0](LICENSE). Files adapted from VLN-CE keep their
MIT license notice, and the material from JanusVLN stays under its authors' copyright; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The license does not cover the model weights, which will be for
non-commercial research use only. Matterport3D, R2R and RxR
are subject to their own licenses and terms of use.
