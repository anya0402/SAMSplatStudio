# SAMSplat Studio

Edit the furniture in a 3D Gaussian-splat scan of a room: find objects, remove them, and drop in new ones made from a single photo.

- **Find objects.** Type names like `couch, chair, table`; [SAM 3](https://huggingface.co/facebook/sam3) segments the room and every Gaussian gets an object label. You can also load your own labels file.
- **Select and remove.** Tick objects in a list to highlight them in 3D, remove them, and undo the removal.
- **Add furniture.** Upload a photo and type what the object is; SAM 3 cuts it out, and you refine the mask by clicking on the photo. [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) then turns it into a 3D splat. Or import a ready-made splat `.ply`.
- **Place and export.** Move, rotate and scale furniture with the editor's tools, then export the scene `.ply` with a matching per-Gaussian labels file.

The 3D view is a self-hosted, patched [SuperSplat](https://github.com/playcanvas/supersplat) editor (v3.9.2) inside a Gradio web app.

---

## Requirements

- **Linux x86_64** machine with an **NVIDIA GPU with 24 GB or more** (e.g. RTX 4090). Two GPUs work best: SAM 3D runs on one and SAM 3 on the other.
- **NVIDIA driver** for CUDA 12.8 or newer. `nvidia-smi` should show "CUDA Version: 12.8" or higher.
- **Conda**, e.g. [Miniforge](https://github.com/conda-forge/miniforge). Run `conda init bash` once and reopen the terminal, so that `conda activate` works.
- **git**, plus a C/C++ compiler (`sudo apt install build-essential` on Ubuntu).
- **About 40 GB of free disk space** for the two environments and the model weights.
- **A Hugging Face account** with approved access to both gated models:
  [facebook/sam3](https://huggingface.co/facebook/sam3) and [facebook/sam-3d-objects](https://huggingface.co/facebook/sam-3d-objects).
  Request access on both pages first; approval can take a while. Then create an access token under *Settings → Access Tokens*.
- **Google Chrome or Microsoft Edge** to open the app; the 3D editor needs WebGPU. This can be your laptop's browser while the app runs on a remote GPU server (see step 4).

The setup creates **two conda environments**:

| Environment | What it runs |
|---|---|
| `samsplat` | The web app, SAM 3 (object finding and photo masks), and the SuperSplat editor build |
| `sam3d-objects` | SAM 3D Objects (photo → 3D splat). It needs its own pinned versions (Python 3.11, PyTorch 2.5.1, CUDA 12.1), so it lives separately. The app starts it automatically when needed. |

The commands below assume both repositories sit in your home folder:
`~/SAMSplatStudio` (this repo) and `~/sam-3d-objects`.

---

## 1. Set up the app

```bash
cd ~
git clone https://github.com/anya0402/SAMSplatStudio.git
cd SAMSplatStudio

conda env create -f environment.yml
conda activate samsplat

# Tell PyTorch where the CUDA compiler and headers are (stored in the env; one time only)
conda env config vars set CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; c = torch.cuda.get_device_capability(); print(f"{c[0]}.{c[1]}")')" \
  CPATH=$CONDA_PREFIX/targets/x86_64-linux/include LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib
conda deactivate && conda activate samsplat

hf auth login                      # paste your Hugging Face token
python scripts/build_editor.py     # downloads SuperSplat v3.9.2, applies our patch, builds editor-dist/ (a few minutes)
```

Check the setup:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# expected: 2.9.1+cu128 12.8 True
python -c "import samsplat.app; print('app OK')"
```

Optionally, compile gsplat now instead of on the first auto-segmentation. This takes a few minutes, once:

```bash
python -c "
import torch; from gsplat import rasterization; d = 'cuda'; N = 100
m = torch.randn(N, 3, device=d) + torch.tensor([0, 0, 5.], device=d)
q = torch.nn.functional.normalize(torch.randn(N, 4, device=d), dim=-1)
img, _, _ = rasterization(m, q, torch.full((N, 3), .05, device=d), torch.ones(N, device=d), torch.rand(N, 3, device=d),
    torch.eye(4, device=d)[None], torch.tensor([[[300., 0, 160], [0, 300., 120], [0, 0, 1]]], device=d), 320, 240)
print('gsplat OK')"
```

> Don't run `pip install -U` in this environment. Upgrading PyTorch to a newer CUDA build breaks gsplat.

---

## 2. Set up SAM 3D Objects

This follows the [official setup guide](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md), with fixes for problems found in practice. Run everything in **one terminal**, in order.

```bash
cd ~
git clone https://github.com/facebookresearch/sam-3d-objects.git
cd sam-3d-objects

# Environment with Python 3.11 (their file pins an exact conda build that may not resolve)
sed -i 's/^\(\s*-\s*\)python=.*/\1python=3.11/' environments/default.yml
conda env create -f environments/default.yml
conda activate sam3d-objects
python --version                   # must say Python 3.11.x
```

Install settings for this terminal. If you open a new terminal before the end of this section, run `conda activate sam3d-objects`, `cd ~/sam-3d-objects` and this block again.

```bash
export PIP_CONFIG_FILE=/dev/null   # ignore pip config files (an unreachable NVIDIA index can end up in them)
export PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu121"
export PIP_FIND_LINKS="https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu121.html"
printf "torch==2.5.1+cu121\ntorchvision==0.20.1+cu121\ntorchaudio==2.5.1+cu121\n" > ~/sam3d-pins.txt
export PIP_CONSTRAINT=~/sam3d-pins.txt   # stops later steps from replacing this PyTorch version
export CUDA_HOME=$CONDA_PREFIX FORCE_CUDA=1 MAX_JOBS=8
export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH
export LIBRARY_PATH=$CONDA_PREFIX/targets/x86_64-linux/lib:$LIBRARY_PATH
```

Install the packages:

```bash
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 torchaudio==2.5.1+cu121
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# expected: 2.5.1+cu121 12.1 True

pip install -e '.[dev]'

# pytorch3d must be compiled against the installed PyTorch (10-20 minutes)
pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
pip install --no-build-isolation flash_attn==2.8.3

pip install --no-build-isolation -e '.[inference]'
python patching/hydra              # patches hydra-core (it is not a package to install)

python -c "import torch, pytorch3d, kaolin, gsplat, flash_attn, xformers, hydra; from pytorch3d import _C; print('all good')"
```

Download the model checkpoints:

```bash
pip install 'huggingface-hub[cli]<1.0'
hf auth login
hf download --repo-type model --local-dir checkpoints/hf-download --max-workers 1 facebook/sam-3d-objects
mv checkpoints/hf-download/checkpoints checkpoints/hf && rm -rf checkpoints/hf-download
ls checkpoints/hf/pipeline.yaml    # must exist
```

Test it on the bundled sample image:

```bash
D=notebook/images/shutterstock_stylish_kidsroom_1640806567
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python ~/SAMSplatStudio/scripts/sam3d_generate.py $D/image.png $D/14.png /tmp/test.ply
ls -lh /tmp/test.ply               # a few MB means SAM 3D works
conda deactivate
```

---

## 3. Start the app

```bash
conda activate samsplat
cd ~/SAMSplatStudio
SAM3D_REPO=~/sam-3d-objects python -m samsplat
```

Wait for `Uvicorn running on http://127.0.0.1:7860`.

---

## 5. Using it

1. **Load a room.** Upload a 3DGS room `.ply`, then do one of these:
   - Type object names (comma-separated) and click **Auto-segment with SAM 3**. Check the preview images: if they look upside down, change **Up axis** and run it again.
   - Upload your own labels `.npy` (and optionally a names `.json`), then click **Load scene**.
   - Click **Load scene** with no labels. The editor's own selection tools still work.
2. **Remove objects.** Tick objects in **Segments** to highlight them, then click **Remove selected**. **Undo last removal** restores them. **Expand editor selection → segments** turns a rough selection made with the editor's tools into the full objects it touches.
3. **Add furniture** using one of the two tabs:
   - **Furniture from photo:** upload a photo (png, jpeg, heic, …), type what it is, and click **Segment**. Choose **add** or **remove** and click on the photo to fix the green mask. Then click **Generate 3D furniture and import**, which takes about one to a few minutes.
   - **Furniture from PLY:** upload a ready-made 3DGS `.ply` and click **Import furniture**.

   The optional **Segment id** gives the new furniture a label in the export. Leave it empty for no label (`-2`).
4. **Place it.** Select the furniture layer in the editor and use its move, rotate and scale tools.
5. **Export.** Click **Export scene** and download the three files:
   - `scene.ply`: the edited scene
   - `labels.npy`: one label per row of `scene.ply`
   - `manifest.json`: what went into the scene.
