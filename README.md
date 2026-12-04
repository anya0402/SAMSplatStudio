# SAMSplat Studio

Select, remove and replace furniture in a 3D Gaussian-splat room. A Gradio side panel drives a
self-hosted, patched [SuperSplat](https://github.com/playcanvas/supersplat) editor (v3.9.2) in an iframe.

```bash
conda env create -f environment.yml
conda activate samsplat
python scripts/build_editor.py   # clones SuperSplat v3.9.2, applies editor-patches/, builds editor-dist/
python -m samsplat               # http://127.0.0.1:7860
```

Inputs: a 3DGS room `.ply`, optionally a labels `.npy` (one integer per Gaussian, in PLY row order;
negative = unassigned) and a names `.json` (`{"3": "sofa"}`).
The editor needs a browser with WebGPU (recent Chrome/Edge), opened via `127.0.0.1`/`localhost`.
