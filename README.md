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

> Meta lists 32 GB of VRAM as the minimum. The app decodes only the Gaussian splat and skips the mesh, which fits in 24 GB.
> If you still run out of memory, add `downsample_ss_dist: 2` to `checkpoints/hf/pipeline.yaml`. That trades a little detail for memory.

---

## 3. Start the app

```bash
conda activate samsplat
cd ~/SAMSplatStudio
SAM3D_REPO=~/sam-3d-objects python -m samsplat
```

Wait for `Uvicorn running on http://127.0.0.1:7860`. To keep it running after you log out, start it inside `tmux` (`tmux new -s samsplat`, detach with Ctrl+B then D).

The first auto-segmentation, photo segmentation and photo → 3D run each download or compile something, so they take longer than later runs.

---

## 4. Open it in the browser

The editor uses WebGPU, which browsers only allow on `localhost`/`127.0.0.1` or HTTPS. Don't open the app by the server's IP address.

- **Desktop with a monitor:** open **http://127.0.0.1:7860** in Chrome on the GPU machine. Chrome on Linux may need WebGPU switched on under `chrome://flags/#enable-unsafe-webgpu`.
- **Remote GPU server (most common):** forward the port from your own computer and use its browser:
  ```bash
  # on your laptop; keep this running
  ssh -N -C -L 7861:127.0.0.1:7860 you@gpu-server
  ```
  Then open **http://127.0.0.1:7861** in Chrome on your laptop. The 3D view renders on the laptop; the AI models run on the server.
  If you use VS Code Remote-SSH, it forwards the port by itself; open the address shown in its *Ports* tab.

The status line at the top of the right panel should say **Editor ready**.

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
   - `manifest.json`: what went into the scene

### File formats

| File | Format |
|---|---|
| Room / furniture `.ply` | Uncompressed 3D Gaussian Splatting PLY (`x y z`, `f_dc_*`, `opacity`, `scale_*`, `rot_*`, optional `f_rest_*`). Plain point clouds and SuperSplat compressed PLYs are rejected with a message. |
| Labels `.npy` | Integer array with one value per Gaussian, in PLY row order. Negative = no object. |
| Names `.json` | `{"3": "sofa", "7": "chair"}` or `{"segments": [{"id": 3, "name": "sofa"}]}` |

---

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `--host`, `--port` | `127.0.0.1`, `7860` | Where the app listens (`python -m samsplat --port 8000`) |
| `--data-dir` | `./.samsplat-data` | Uploads, generated furniture and exports |
| `SAM3D_REPO` | `./sam-3d-objects` | Folder of the SAM 3D Objects checkout (must contain `checkpoints/hf/pipeline.yaml`) |
| `SAM3D_ENV` | `sam3d-objects` | Name of its conda environment |
| `SAM3D_GPU` | last GPU | GPU used for SAM 3D when there are several |
| `SAM3_MODEL_ID` | `facebook/sam3` | SAM 3 weights used for photo masks (a Hub id or a local folder) |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Browser: "This site can't be reached" | The SSH tunnel isn't running, or you're using the wrong port. Keep the `ssh -L` command open and use the laptop-side port (7861 above). |
| Status says **Editor not ready** | Open the page via `127.0.0.1`/`localhost` in Chrome or Edge. If it says the editor isn't built, run `python scripts/build_editor.py`. |
| Big rooms take long to appear | The whole `.ply` travels to the browser, so 100+ MB over a slow tunnel takes minutes. Wait until the room appears before using the buttons. `ssh -C` helps a little. |
| `gsplat_cuda.so: cannot open shared object file` | gsplat failed to compile. Check that `torch.version.cuda` and `nvcc --version` both say 12.8, then `rm -rf ~/.cache/torch_extensions` and try again. |
| Generate: "SAM 3D Objects not found" | `SAM3D_REPO` doesn't point at the folder containing `checkpoints/hf/pipeline.yaml`. |
| Generate fails mentioning `conda` | Start the app from a terminal where `conda activate` works, and check that the env is named `sam3d-objects` (or set `SAM3D_ENV`). |
| Generate: CUDA out of memory | Add `downsample_ss_dist: 2` to `~/sam-3d-objects/checkpoints/hf/pipeline.yaml`. |
| SAM 3D install: `pypi.ngc.nvidia.com` errors | Make sure `PIP_CONFIG_FILE=/dev/null` is set in that terminal. |
| SAM 3D install: "detected CUDA version mismatches PyTorch" | PyTorch got replaced. Set `PIP_CONSTRAINT` as shown and reinstall `torch==2.5.1+cu121`. |
| SAM 3D install: Python is not 3.11 | `conda activate` didn't work, and pip installed into `base`. Run `conda init bash`, reopen the terminal, and check `which python`. |
| Model download fails with 401/403 | Your Hugging Face access to that model isn't approved yet, or you aren't logged in (`hf auth login`). |

---

## Project layout

```
samsplat/app.py          web app: API for the editor + Gradio UI
samsplat/scene.py        PLY/label checks, scene storage, export with label alignment check
samsplat/segment.py      auto-segmentation: renders views with gsplat, segments them with SAM 3, votes labels onto Gaussians
samsplat/sam.py          furniture from a photo: SAM 3 masks, then SAM 3D Objects
samsplat/static/bridge.js  browser side of the app <-> editor messaging
scripts/build_editor.py  clones SuperSplat v3.9.2, applies editor-patches/, builds editor-dist/
scripts/sam3d_generate.py  photo + mask -> splat .ply (runs inside the sam3d-objects env)
editor-patches/          our changes to SuperSplat
```

## Licenses

SuperSplat is MIT-licensed. SAM 3 and SAM 3D Objects are released by Meta under their own licenses (see their Hugging Face pages). By downloading the weights you accept those terms.
