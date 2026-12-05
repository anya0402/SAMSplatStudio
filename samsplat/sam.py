"""Furniture from one photo: SAM 3 makes the mask (text prompt + clicks), SAM 3D Objects turns photo + mask into a splat."""
import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # lets PIL open iPhone .heic/.heif photos

SAM3 = os.environ.get("SAM3_MODEL_ID", "facebook/sam3")
WORKER = Path(__file__).parent.parent / "scripts" / "sam3d_generate.py"
models = {}  # "text" -> (Sam3Model, processor), "clicks" -> (Sam3TrackerModel, processor); loaded on first use
lock = threading.Lock()  # one SAM 3 call at a time


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load_photo(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((1600, 1600))  # phone photos are huge; SAM 3 works at ~1000 px anyway
    return image


def text_mask(image, prompt):
    """The highest-scoring SAM 3 instance for a text prompt, as a bool array, or None if nothing matched."""
    with lock, torch.inference_mode():
        if "text" not in models:
            from transformers import Sam3Model, Sam3Processor
            models["text"] = (Sam3Model.from_pretrained(SAM3).to(device()).eval(), Sam3Processor.from_pretrained(SAM3))
        model, processor = models["text"]
        inputs = processor(images=image, text=prompt, return_tensors="pt").to(device())
        result = processor.post_process_instance_segmentation(
            model(**inputs), threshold=0.5, mask_threshold=0.5, target_sizes=inputs["original_sizes"].tolist())[0]
        if len(result["scores"]) == 0:
            return None
        return result["masks"][result["scores"].argmax()].cpu().numpy().astype(bool)


def click_mask(image, points, labels, box):
    """SAM 3 mask from clicks (label 1 = add, 0 = remove), guided by the box of the text mask if there is one."""
    with lock, torch.inference_mode():
        if "clicks" not in models:
            from transformers import Sam3TrackerModel, Sam3TrackerProcessor
            models["clicks"] = (Sam3TrackerModel.from_pretrained(SAM3).to(device()).eval(),
                                Sam3TrackerProcessor.from_pretrained(SAM3))
        model, processor = models["clicks"]
        boxes = {"input_boxes": [[box]]} if box else {}
        inputs = processor(images=image, input_points=[[points]], input_labels=[[labels]],
                           return_tensors="pt", **boxes).to(device())
        masks = model(**inputs, multimask_output=False).pred_masks.cpu()
        return processor.post_process_masks(masks, inputs["original_sizes"])[0][0, 0].numpy().astype(bool)


def overlay(image, mask, points, labels):
    """The photo with the mask tinted green and the clicks drawn as green (add) / red (remove) dots."""
    pixels = np.array(image)
    if mask is not None:
        pixels[mask] = pixels[mask] // 2 + np.array([0, 110, 0], dtype=np.uint8)
    out = Image.fromarray(pixels)
    draw = ImageDraw.Draw(out)
    r = max(4, max(out.size) // 150)
    for (x, y), label in zip(points, labels):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(40, 220, 80) if label else (230, 40, 40), outline="white", width=2)
    return out


def generate_splat(image, mask, folder):
    """Run SAM 3D Objects (in its own conda env, from its repo folder) on photo + mask; return the .ply path."""
    repo = Path(os.environ.get("SAM3D_REPO", "sam-3d-objects")).expanduser().resolve()
    if not (repo / "checkpoints" / "hf" / "pipeline.yaml").is_file():
        raise RuntimeError(f"SAM 3D Objects not found at {repo}. It needs Linux and an NVIDIA GPU with 24 GB or more; "
                           "install it (see README) and set SAM3D_REPO to its folder.")
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}  # less fragmentation, fewer OOMs
    if torch.cuda.device_count() > 1:  # SAM 3D gets the last GPU to itself; SAM 3 stays on GPU 0
        env["CUDA_VISIBLE_DEVICES"] = os.environ.get("SAM3D_GPU", str(torch.cuda.device_count() - 1))
    elif device() == "cuda":  # one GPU: free SAM 3's memory first (it reloads in seconds when needed again)
        models.clear()
        torch.cuda.empty_cache()
    folder.mkdir(parents=True, exist_ok=True)
    image.save(folder / "photo.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(folder / "mask.png")
    ply = folder / "furniture.ply"
    cmd = ["conda", "run", "-n", os.environ.get("SAM3D_ENV", "sam3d-objects"), "python", str(WORKER),
           str(folder / "photo.png"), str(folder / "mask.png"), str(ply)]
    done = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True)
    print(done.stdout, done.stderr)
    if done.returncode != 0 or not ply.is_file():
        raise RuntimeError("SAM 3D Objects failed:\n" + done.stderr[-1500:])
    return ply
