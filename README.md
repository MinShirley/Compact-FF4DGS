# Compact and Unified Feed-Forward 4D Gaussian Splatting

[Project page](https://minshirley.github.io/Compact-and-Unified-Feed-Forward-4D-Gaussian-Splatting/) | [Paper](https://arxiv.org/abs/2612.40687) | [Checkpoint](https://huggingface.co/MinShirley/Compact-and-Unified-Feed-Forward-4D-Gaussian-Splatting)

Training and inference code. Our method reconstructs one compact 4D Gaussian representation from synchronized, unposed multi-view videos in a feed-forward manner.

| Path | Content |
|---|---|
| `example/run.py`, `example/code` | Inference and evaluation on N3DV and ExoRecon |
| `example/prepare_scene.py` | Data preprocessing for inference |
| `train.sh` | Training launcher (`stage1`, `stage2`) |
| `stages/01_base_10000/code` | Stage 1 training code |
| `stages/02_finetune/code` | Stage 2 training code |

Each stage keeps the exact code it was trained with, so the three code folders overlap.

## Installation

Tested on Linux x86_64 with Python 3.12 and PyTorch 2.10.0+cu128. Writing videos requires FFmpeg with `libx264`.

```bash
git clone --single-branch https://github.com/MinShirley/Compact-and-Unified-Feed-Forward-4D-Gaussian-Splatting.git FF4DGS
cd FF4DGS

conda create --override-channels -c conda-forge --prefix "$PWD/.conda" --file conda-linux-64.lock
conda activate "$PWD/.conda"
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$CUDA_HOME/targets/x86_64-linux/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_CUDA_ARCH_LIST="10.0+PTX"   # change to match your GPU

python -m pip install -r requirements.txt
python -m pip install --no-build-isolation -r requirements-cuda-build.txt
```

## Checkpoints

Our checkpoint, from [Hugging Face](https://huggingface.co/MinShirley/Compact-and-Unified-Feed-Forward-4D-Gaussian-Splatting) (3.3 GB, weights only):

```bash
hf download MinShirley/Compact-and-Unified-Feed-Forward-4D-Gaussian-Splatting 20261117_044818_ddp4_seed2_from10k_nosh_5k_step1500.ckpt --local-dir assets/trained
```

Pretrained weights of the components we build on:

```bash
hf download HyebinKim/FineSplat train/stage1_224res.pt \
  --revision 9998096d15858e7aa77d3e4f93ad1b5bb33f15cf --local-dir assets/checkpoints/FineSplat
hf download depth-anything/DA3-LARGE-1.1 model.safetensors config.json \
  --revision 0e109ae307c5982f319a67cf6f9f99ccdc0ec97c --local-dir assets/checkpoints/DA3-LARGE-1.1
hf download bralani01/nopo4d model.safetensors config.json \
  --revision 21791fbf73c63b5e96f0ae95d21097bd643a8b11 --local-dir assets/checkpoints/nopo4d
hf download MemorySlices/Tartan-C-T-TSKH-spring540x960-M model.safetensors \
  --revision eb97ef34ba5d856c3fa2cdcd073150c057ac8b69 \
  --local-dir assets/checkpoints/SEA-RAFT-Tartan-C-T-TSKH-spring540x960-M
for weights in alexnet-owt-7be5be79.pth vgg16-397923af.pth resnet34-b627a593.pth; do
  curl -fL --create-dirs -o "assets/checkpoints/torch/hub/checkpoints/$weights" "https://download.pytorch.org/models/$weights"
done
```

## Data

The datasets are not included.

- **N3DV**: download the scenes from [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) and unzip them.
- **EgoExo4D** (ExoRecon scenes and training): request access at [ego-exo4d-data.org](https://ego-exo4d-data.org/), then download the parts `metadata`, `take_trajectory`, and `downscaled_takes/448`.

Convert the evaluation scenes to 448×448 with their calibration:

```bash
python example/prepare_scene.py n3dv /path/to/N3DV/cut_roasted_beef
python example/prepare_scene.py exorecon /path/to/EgoExo4D/takes/iiith_cooking_123_2
```

Several folders can be passed at once. We evaluate on these scenes, using the first 295 frames:

- N3DV: `coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon_1`, `flame_steak`, `sear_steak`
- ExoRecon: `cmu_soccer07_3`, `iiith_cooking_123_2`, `nus_cpr_08_1`, `unc_basketball_03-16-23_01_18`, `uniandes_basketball_002_17`

Training reads the raw EgoExo4D videos directly and needs no preprocessing.

## Inference and evaluation

Inference uses one GPU.

```bash
python example/run.py n3dv --scene cut_roasted_beef
python example/run.py exorecon --scene iiith_cooking_123_2
```

- `--scene all` runs every prepared scene.
- `--no-video` computes metrics only.
- `--export-ply 147` saves the Gaussians at frame 147 as a PLY file instead of evaluating.

Results are written to `example/outputs/`. Averages over the evaluation scenes (448×448):

| Dataset | Evaluated on | Scenes | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|
| N3DV | Novel time & view (held-out camera) | 6 | 22.29 | 0.693 | 0.180 |
| ExoRecon | Novel time (input camera) | 5 | 26.31 | 0.846 | 0.107 |

## Training

Training uses 4 GPUs. The EgoExo4D folder must contain `takes/`. The N3DV scene, in its original format, is used for periodic evaluation.

```bash
data_args=(
  "dataset.exo4d_otf.root=/path/to/EgoExo4D"
  "train.n3dv_video.scene_root=/path/to/N3DV/cook_spinach"
)
./train.sh stage1 "${data_args[@]}"

export FF4DGS_STAGE1_CHECKPOINT=/path/to/stage1.ckpt
./train.sh stage2 "${data_args[@]}"
```

`./train.sh stage2 --check-config` prints the configuration without training. Outputs are written to `runs/`. Stage 2 is configured for 10,000 steps; the released checkpoint was saved at step 1,500.

## Citation

```bibtex
@article{lee2026compact,
  title         = {Compact and Unified Feed-Forward 4D Gaussian Splatting},
  author        = {Lee, Minseo and Park, Joonhyuk and Lee, Byeonghyeon and Roh, Minhyeok and
                   Lee, Bongho and Kim, Joonsoo and Park, Eunbyung},
  journal       = {arXiv preprint arXiv:2612.40687},
  year          = {2026},
  eprint        = {2612.40687},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgements

This code builds on [NoPo4D](https://github.com/bralani/NoPo4D) and [FineSplat](https://github.com/hyebinny/FineSplat) (MIT, see `third_party_licenses/`), and includes parts of Depth Anything 3 and SEA-RAFT (licenses in `ff4dgs/vendor`).
