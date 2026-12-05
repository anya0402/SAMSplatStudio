import gc
import json
import uuid

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay, cKDTree

from samsplat.scene import data_dir, read_splat_ply
from gsplat import rasterization
from PIL import Image

SH_C0 = 0.28209479177387814
UP_AXES = {"+Z": (0, 0, 1), "-Z": (0, 0, -1), "+Y": (0, 1, 0), "-Y": (0, -1, 0),
           "+X": (1, 0, 0), "-X": (-1, 0, 0)}
PALETTE = np.array([[1, .2, .2], [.2, .6, 1], [.2, .9, .3], [1, .8, .1], [.8, .3, 1], [.1, .9, .9]])
FREE_SAM_AFTER = False  # True: unload SAM 3 after each run (frees VRAM, but reloads next time)
_sam = {}


def load_gaussians(path, device="cuda"):
    v = read_splat_ply(path)
    def t(cols):
        return torch.tensor(np.stack([v[c] for c in cols], 1), dtype=torch.float32, device=device)

    means = t("xyz")
    quats = torch.nn.functional.normalize(t([f"rot_{i}" for i in range(4)]), dim=-1)  # wxyz
    scales = torch.exp(t([f"scale_{i}" for i in range(3)]))
    opac = torch.sigmoid(torch.tensor(v["opacity"].astype(np.float32), device=device))
    colors = (0.5 + SH_C0 * t([f"f_dc_{i}" for i in range(3)])).clamp(0, 1)  # DC term only
    return means, quats, scales, opac, colors


def sample_views(means, n, size, up, hfov=75.0, seed=0):
    """Cameras on a ring around the scene, above the furniture, looking inward and down."""
    rng = np.random.default_rng(seed)
    pts = means.cpu().numpy()
    up = np.asarray(up, float)
    up = up / np.linalg.norm(up)
    a = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 1, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    h = pts @ up
    floor, top = np.percentile(h, 2), np.percentile(h, 98)
    plane = np.stack([pts @ a, pts @ b], 1)
    ctr = np.median(plane, 0)
    R = np.percentile(np.linalg.norm(plane - ctr, axis=1), 85)
    f = size / (2 * np.tan(np.radians(hfov) / 2))
    K = torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]], dtype=torch.float32, device=means.device)
    views = []
    for _ in range(n):
        th, rho = rng.uniform(0, 2 * np.pi), R * rng.uniform(0.35, 1.15)
        p2 = ctr + rho * np.array([np.cos(th), np.sin(th)])
        pos = p2[0] * a + p2[1] * b + (floor + (top - floor) * rng.uniform(0.3, 0.9)) * up
        t2 = ctr + rng.uniform(-0.4, 0.4, 2) * R
        tgt = t2[0] * a + t2[1] * b + (floor + 0.2 * (top - floor)) * up
        fwd = tgt - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(-up, fwd)
        if np.linalg.norm(right) < 1e-3:
            continue
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        c2w = np.eye(4)
        c2w[:3, :3] = np.stack([right, down, fwd], 1)
        c2w[:3, 3] = pos
        views.append((torch.tensor(np.linalg.inv(c2w), dtype=torch.float32, device=means.device), K))
    return views

@torch.no_grad()
def render(g, w2c, K, size):
    means, quats, scales, opac, colors = g
    out, alpha, _ = rasterization(means, quats, scales, opac, colors, w2c[None], K[None],
                                  size, size, render_mode="RGB+ED")
    return out[0, ..., :3].clamp(0, 1), out[0, ..., 3], alpha[0, ..., 0]


# ---------- SAM 3 ----------
def _sam3():
    if "p" not in _sam:
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        _sam["p"] = Sam3Processor(build_sam3_image_model())
    return _sam["p"]


@torch.no_grad()
def class_map(rgb, prompts, min_score):
    """H x W map of prompt index per pixel (-1 = none). Higher-scoring masks are painted last."""
    p = _sam3()
    h, w = rgb.shape[:2]
    cmap = torch.full((h, w), -1, dtype=torch.long, device=rgb.device)
    img = Image.fromarray((rgb.cpu().numpy() * 255).astype(np.uint8))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        state = p.set_image(img)
        for ci, text in enumerate(prompts):
            if hasattr(p, "reset_all_prompts"):
                p.reset_all_prompts(state)
            out = p.set_text_prompt(state=state, prompt=text)
            for m, s in sorted(zip(out["masks"], out["scores"]), key=lambda t: float(t[1])):
                if float(s) < min_score:
                    continue
                m = m.reshape(h, w)
                m = m > 0.5 if m.is_floating_point() else m.bool()
                cmap[m.to(cmap.device)] = ci
    return cmap


# ---------- voting ----------
def project(means, w2c, K, depth, tol=0.08):
    """Indices of Gaussians visible in this view (center agrees with rendered depth) and their pixels."""
    size = depth.shape[0]
    cam = means @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    uvw = cam @ K.T
    zc = z.clamp(min=1e-6)
    u, v = (uvw[:, 0] / zc).round().long(), (uvw[:, 1] / zc).round().long()
    ok = (z > 0.05) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
    idx = ok.nonzero().squeeze(1)
    u, v, z = u[idx], v[idx], z[idx]
    d = depth[v, u]
    vis = (z - d).abs() < tol * d
    return idx[vis], u[vis], v[vis]


# ---------- completing instances (3D post-processing) ----------
def propagate(pts, nbr, labels, allowed, n_ids, k=16, frac=0.2, iters=10):
    """Unlabeled Gaussians join the label that enough of their k nearest neighbours share."""
    for _ in range(iters):
        idx = np.flatnonzero(allowed & (labels < 0))
        if idx.size == 0:
            break
        nl = labels[nbr[idx]]
        valid = nl >= 0
        rows = np.repeat(np.arange(idx.size), k)[valid.ravel()]
        cnt = np.bincount(rows * n_ids + nl[valid],
                          minlength=idx.size * n_ids).reshape(idx.size, n_ids)
        take = cnt.max(1) >= frac * k
        if not take.any():
            break
        labels[idx[take]] = cnt.argmax(1)[take]
    return labels


def grow_by_color(pts, rgb, nbr, labels, allowed, n_ids, k=16, z=2.0, min_nb=2, iters=12):
    """Grow each instance into adjacent unlabeled Gaussians whose color matches the instance."""
    mu, sd = np.zeros((n_ids, 3)), np.ones((n_ids, 3))
    for i in range(n_ids):
        c = rgb[labels == i]
        if len(c):
            mu[i] = np.median(c, 0)
            sd[i] = np.maximum(1.4826 * np.median(np.abs(c - mu[i]), 0), 0.04)
    for _ in range(iters):
        idx = np.flatnonzero(allowed & (labels < 0))
        if idx.size == 0:
            break
        nl = labels[nbr[idx]]
        valid = nl >= 0
        rows = np.repeat(np.arange(idx.size), k)[valid.ravel()]
        cnt = np.bincount(rows * n_ids + nl[valid],
                          minlength=idx.size * n_ids).reshape(idx.size, n_ids)
        best = cnt.argmax(1)
        color_ok = (np.abs(rgb[idx] - mu[best]) / sd[best]).max(1) < z
        ok = (cnt.max(1) >= min_nb) & color_ok
        if not ok.any():
            break
        labels[idx[ok]] = best[ok]
    return labels


def fill_hull(pts, labels, allowed, n_ids):
    """Absorb unlabeled Gaussians inside each instance's convex hull (covers hidden interiors)."""
    for lid in range(n_ids):
        m = np.flatnonzero(labels == lid)
        if m.size < 50:
            continue
        p = pts[m]
        d = np.linalg.norm(p - np.median(p, 0), axis=1)
        p = p[d < np.percentile(d, 98)]
        try:
            tri = Delaunay(p[ConvexHull(p).vertices])
        except Exception:
            continue
        box = np.all((pts >= p.min(0)) & (pts <= p.max(0)), 1)
        cand = np.flatnonzero(allowed & (labels < 0) & box)
        labels[cand[tri.find_simplex(pts[cand]) >= 0]] = lid
    return labels


# ---------- main entry ----------
def segment_splat(ply_path, prompts, n_views=40, size=640, up=(0, 0, 1), min_score=0.4,
                  vote_frac=0.15, erode=2, progress=None):
    """Returns (labels int32[N], names {id: str}, preview images)."""
    dev = "cuda"
    g = load_gaussians(ply_path, dev)
    means = g[0]
    N, C = means.shape[0], len(prompts)
    pts = means.cpu().numpy()
    lo, hi = np.percentile(pts, 0.5, 0), np.percentile(pts, 99.5, 0)
    diag = float(np.linalg.norm(hi - lo))

    votes = torch.zeros(N, C, device=dev)
    seen = torch.zeros(N, device=dev)
    fg = torch.zeros(N, device=dev)
    previews, used = [], 0
    for w2c, K in sample_views(means, n_views * 2, size, up):
        if used >= n_views:
            break
        rgb, depth, alpha = render(g, w2c, K, size)
        if alpha.mean() < 0.5 or depth.median() < 0.03 * diag:
            continue
        cmap = class_map(rgb, prompts, min_score)
        idx, u, v = project(means, w2c, K, depth)
        c = cmap[v, u]
        hit = c >= 0
        seen[idx] += 1
        fg[idx[hit]] += 1
        votes[idx[hit], c[hit]] += 1
        if len(previews) < 4:
            img, m = rgb.cpu().numpy().copy(), (cmap >= 0).cpu().numpy()
            col = PALETTE[cmap.cpu().numpy()[m] % len(PALETTE)]
            img[m] = 0.5 * img[m] + 0.5 * col
            previews.append((img * 255).astype(np.uint8))
        used += 1
        if progress:
            progress(used / n_views * 0.9, desc=f"SAM 3 on view {used}/{n_views}")
    if used == 0:
        raise RuntimeError("No usable views were rendered. Try a different Up axis.")

    best = votes.argmax(1)
    frac = votes.max(1).values / seen.clamp(min=1)
    cls = torch.where((seen >= 2) & (votes.max(1).values >= 2) & (frac >= vote_frac),
                      best, torch.full_like(best, -1)).cpu().numpy()
    confident_bg = ((seen >= 4) & (fg / seen.clamp(min=1) < 0.05)).cpu().numpy()
    rgb = g[4].cpu().numpy()
    del g, votes, seen, fg
    torch.cuda.empty_cache()

    # --- split each class into instances: erode the voxel grid so thin bridges break, then label ---
    if progress:
        progress(0.93, desc="Splitting instances")
    inside = np.all((pts >= lo) & (pts <= hi), 1)
    vox = diag / 300
    min_count = max(300, int(3e-4 * N))
    labels = np.full(N, -1, np.int32)
    names, next_id = {}, 0
    st = np.ones((3, 3, 3))
    for ci, text in enumerate(prompts):
        sel = np.flatnonzero((cls == ci) & inside)
        if sel.size == 0:
            continue
        ijk = np.floor((pts[sel] - lo) / vox).astype(int)
        grid = np.zeros(ijk.max(0) + 1, bool)
        grid[tuple(ijk.T)] = True
        core = ndimage.binary_erosion(grid, structure=st, iterations=erode)
        if not core.any():
            core = grid
        comp, n = ndimage.label(core, structure=st)
        lab = comp[tuple(ijk.T)]
        has = lab > 0
        if not has.all():
            _, nn = cKDTree(pts[sel[has]]).query(pts[sel[~has]], workers=-1)
            lab[~has] = lab[has][nn]
        counts = np.bincount(lab, minlength=n + 1)
        order = [k for k in np.argsort(-counts[1:]) + 1 if counts[k] >= min_count]
        print(f"{text}: instance sizes {[int(counts[k]) for k in order]}")
        for rank, k in enumerate(order, 1):
            labels[sel[lab == k]] = next_id
            names[next_id] = f"{text} {rank}" if len(order) > 1 else text
            next_id += 1
    print("after clustering:", int((labels >= 0).sum()))

    # --- complete each instance: neighbour propagation, color growth, hull fill ---
    if next_id:
        if progress:
            progress(0.96, desc="Completing instances")
        allowed = inside & ~confident_bg
        nbr = cKDTree(pts).query(pts, k=17, workers=-1)[1][:, 1:]
        labels = propagate(pts, nbr, labels, allowed, next_id, iters=10)
        print("after propagate:", int((labels >= 0).sum()))
        labels = grow_by_color(pts, rgb, nbr, labels, allowed, next_id)
        print("after color grow:", int((labels >= 0).sum()))
        labels = fill_hull(pts, labels, allowed, next_id)
        print("after hull fill:", int((labels >= 0).sum()))

    if FREE_SAM_AFTER:
        _sam.clear()
        gc.collect()
        torch.cuda.empty_cache()
    if progress:
        progress(1.0, desc="Done")
    return labels, names, previews


def save_result(labels, names):
    folder = data_dir() / "autoseg" / uuid.uuid4().hex[:12]
    folder.mkdir(parents=True)
    np.save(folder / "labels.npy", labels)
    (folder / "names.json").write_text(json.dumps(
        {"segments": [{"id": i, "name": n} for i, n in names.items()]}))
    return str(folder / "labels.npy"), str(folder / "names.json")