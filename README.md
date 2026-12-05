# SAMSplat Studio

Select, remove and replace furniture in a 3D Gaussian-splat room. A Gradio side panel drives a
self-hosted, patched [SuperSplat](https://github.com/playcanvas/supersplat) editor (v3.9.2) in an iframe.
New furniture is made from one photo: [SAM 3](https://huggingface.co/facebook/sam3) cuts the object out
(text prompt, refined by clicks) and [SAM 3D Objects](https://huggingface.co/facebook/sam-3d-objects) turns it into a splat.

```bash
conda env create -f environment.yml
conda activate samsplat
hf auth login                    # SAM 3 weights are gated: request access at huggingface.co/facebook/sam3 first
python scripts/build_editor.py   # clones SuperSplat v3.9.2, applies editor-patches/, builds editor-dist/
python -m samsplat               # http://127.0.0.1:7860
```

Inputs: a 3DGS room `.ply`, optionally a labels `.npy` (one integer per Gaussian, in PLY row order;
negative = unassigned) and a names `.json` (`{"3": "sofa"}`).
The editor needs a browser with WebGPU (recent Chrome/Edge), opened via `127.0.0.1`/`localhost`.

## Furniture from a photo (SAM 3D Objects)

SAM 3 runs in the app (CUDA, Apple Metal or CPU). SAM 3D Objects needs Linux and an NVIDIA GPU, and lives in
its own conda env. Officially it needs 32 GB of VRAM; we decode only the Gaussians (no mesh), which fits in 24 GB.
With two GPUs, SAM 3D runs on the last one (`SAM3D_GPU=...` to change) and SAM 3 on GPU 0. Install it once, following its
[setup guide](https://github.com/facebookresearch/sam-3d-objects/blob/main/doc/setup.md)
(this creates the `sam3d-objects` env and downloads the gated checkpoints to `checkpoints/hf/`), then point the app at it:

```bash
SAM3D_REPO=/path/to/sam-3d-objects python -m samsplat    # SAM3D_ENV=... if your env is not named sam3d-objects
```

The app runs `scripts/sam3d_generate.py` in that env for each photo, then imports the result into the editor.
