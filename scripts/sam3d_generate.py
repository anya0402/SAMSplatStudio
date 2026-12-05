"""Photo + mask -> Gaussian splat .ply with SAM 3D Objects.

Runs inside the sam3d-objects conda env, from the sam-3d-objects repo folder (the app does this for you):
    python sam3d_generate.py photo.png mask.png out.ply
"""
import sys

import numpy as np
from PIL import Image

sys.path.append("notebook")
from inference import Inference  # noqa: E402  (lives in sam-3d-objects/notebook)

photo, mask, out = sys.argv[1:]
image = np.array(Image.open(photo).convert("RGB"))
mask = np.array(Image.open(mask).convert("L")) > 0
inference = Inference("checkpoints/hf/pipeline.yaml", compile=False)
# Same settings as Inference.__call__, but only the Gaussians are decoded: skipping the mesh
# decoder is what lets this fit on a 24 GB GPU (sam-3d-objects issue #6).
output = inference._pipeline.run(
    inference.merge_mask_to_rgba(image, mask), None, seed=42, stage1_only=False,
    with_mesh_postprocess=False, with_texture_baking=False, with_layout_postprocess=False,
    use_vertex_color=True, decode_formats=["gaussian"])
output["gs"].save_ply(out)
