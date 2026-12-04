"""Scenes, labels, furniture and exports. All state lives in two dicts plus files under the data dir."""
import io
import json
import os
import shutil
import uuid
from pathlib import Path

import numpy as np
from plyfile import PlyData

GAUSSIAN_FIELDS = (["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"]
                   + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])

scenes = {}     # scene id -> scene dict
furniture = {}  # furniture id -> dict


def data_dir():
    return Path(os.environ.get("SAMSPLAT_DATA_DIR", ".samsplat-data")).resolve()


def read_splat_ply(path):
    """Read a 3D Gaussian Splatting PLY (path or file object) and return its vertex array."""
    try:
        ply = PlyData.read(path if hasattr(path, "read") else str(path))
    except Exception as e:
        raise ValueError(f"Not a valid PLY file ({e}). Expected a 3D Gaussian Splatting .ply.")
    elements = [e.name for e in ply.elements]
    if "chunk" in elements:
        raise ValueError("This is a SuperSplat compressed PLY. Export an uncompressed .ply instead.")
    if "vertex" not in elements:
        raise ValueError("The PLY has no 'vertex' element.")
    vertex = ply["vertex"].data
    names = vertex.dtype.names
    missing = [f for f in GAUSSIAN_FIELDS if f not in names]
    if len(missing) > 3 and all(c in names for c in ("red", "green", "blue")):
        raise ValueError("This is an ordinary coloured point cloud, not a Gaussian splat.")
    if missing:
        raise ValueError("The PLY is not a Gaussian splat; missing properties: " + ", ".join(missing))
    n_rest = sum(n.startswith("f_rest_") for n in names)
    if n_rest not in (0, 9, 24, 45):
        raise ValueError(f"Unsupported number of f_rest_* properties: {n_rest} (expected 0, 9, 24 or 45).")
    if len(vertex) == 0:
        raise ValueError("The PLY contains no Gaussians.")
    return vertex


def load_labels(path, n):
    """Load a labels .npy: one integer per Gaussian, in PLY row order. Negative = unassigned."""
    labels = np.load(path, allow_pickle=False)
    if labels.dtype.kind not in "iu":
        raise ValueError(f"Labels must be integers, got dtype {labels.dtype}.")
    if labels.shape not in ((n,), (n, 1)):
        raise ValueError(f"Labels have shape {labels.shape} but the room has {n} Gaussians (need ({n},)).")
    labels = labels.reshape(n)
    if labels.size and (labels.min() < -2**31 or labels.max() >= 2**31):
        raise ValueError("Label values do not fit in int32.")
    return labels.astype(np.int32)


def load_names(path):
    """Read segment names from {"segments": [{"id", "name"}]} or {"3": "sofa"}."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and "segments" in data:
        return {int(s["id"]): str(s["name"]) for s in data["segments"]}
    return {int(k): str(v) for k, v in data.items()}


def add_scene(room_path, labels_path, names_path, name):
    vertex = read_splat_ply(room_path)
    n = len(vertex)
    labels = load_labels(labels_path, n) if labels_path else None
    names = load_names(names_path) if names_path else {}
    scene_id = uuid.uuid4().hex[:12]
    folder = data_dir() / "scenes" / scene_id
    folder.mkdir(parents=True)
    shutil.copyfile(room_path, folder / "room.ply")  # the immutable original
    segments = []
    if labels is not None:
        ids, counts = np.unique(labels[labels >= 0], return_counts=True)
        segments = [(int(i), names.get(int(i), f"segment {i}"), int(c)) for i, c in zip(ids, counts)]
    scenes[scene_id] = {"id": scene_id, "dir": folder, "n": n, "name": name,
                        "labels": labels, "names": names, "segments": segments}
    return scenes[scene_id]


def add_furniture(scene_id, path, name, segment_id):
    n = len(read_splat_ply(path))
    furniture_id = uuid.uuid4().hex[:12]
    folder = data_dir() / "furniture" / furniture_id
    folder.mkdir(parents=True)
    shutil.copyfile(path, folder / "furniture.ply")
    furniture[furniture_id] = {"id": furniture_id, "scene": scene_id, "name": name, "n": n,
                               "segment_id": segment_id, "path": folder / "furniture.ply"}
    return furniture[furniture_id]


def export(scene_id, ply_bytes, provenance, manifest):
    """Check an editor export and write scene.ply, labels.npy and manifest.json.

    The editor reorders Gaussians on load, so labels are looked up through provenance:
    each exported row says which layer and which row of the ORIGINAL file it came from.
    """
    scene = scenes[scene_id]
    exported = read_splat_ply(io.BytesIO(ply_bytes))
    rows = len(exported)
    provenance = np.asarray(provenance, dtype=np.int64)
    if provenance.shape != (rows, 2):
        raise ValueError(f"Row count mismatch: the PLY has {rows} rows but provenance has shape {provenance.shape}.")
    layers = manifest["layers"]
    warnings = []
    labels = np.full(rows, -1, dtype=np.int32)
    room_rows = np.zeros(rows, dtype=bool)
    layer_index, file_row = provenance.T
    if layer_index.min(initial=0) < 0 or layer_index.max(initial=0) >= len(layers):
        raise ValueError("Provenance refers to a layer that is not in the manifest.")
    for i, layer in enumerate(layers):
        mine = layer_index == i
        if layer["kind"] == "room":
            limit = scene["n"]
            room_rows |= mine
            if scene["labels"] is not None and mine.any():
                labels[mine] = scene["labels"][file_row[mine]]
        else:
            f = furniture[layer["furnitureId"]]
            limit = f["n"]
            labels[mine] = -2 if f["segment_id"] is None else f["segment_id"]
        if mine.any() and (file_row[mine].min() < 0 or file_row[mine].max() >= limit):
            raise ValueError(f"Layer {i}: file row out of range [0, {limit}).")
    if scene["labels"] is None and room_rows.any():
        warnings.append("The scene has no labels, so all room rows are exported as -1.")

    if room_rows.any():
        original = read_splat_ply(scene["dir"] / "room.ply")
        original_xyz = np.stack([original[c] for c in "xyz"], 1).astype(np.float64)
        matrix = manifest.get("matrix")
        if matrix is None:
            warnings.append("The room was moved in the editor; the label alignment check was skipped.")
        else:
            m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
            expected = original_xyz @ m[:3, :3].T + m[:3, 3]
            got = np.stack([exported[c] for c in "xyz"], 1).astype(np.float64)[room_rows]
            extent = max(float(np.nanmax(np.nanmax(expected, 0) - np.nanmin(expected, 0))), 1e-6)
            if not np.allclose(got, expected[file_row[room_rows]], rtol=0, atol=1e-4 * extent, equal_nan=True):
                raise ValueError("Exported room positions do not match the original file rows; "
                                 "labels would be misaligned, so the export was rejected.")

    export_id = uuid.uuid4().hex[:12]
    folder = data_dir() / "exports" / export_id
    folder.mkdir(parents=True)
    (folder / "scene.ply").write_bytes(ply_bytes)
    np.save(folder / "labels.npy", labels)
    (folder / "manifest.json").write_text(json.dumps({**manifest, "rows": rows, "warnings": warnings}, indent=2))
    return {"id": export_id, "rows": rows, "warnings": warnings,
            "ply": folder / "scene.ply", "labels": folder / "labels.npy", "manifest": folder / "manifest.json"}
