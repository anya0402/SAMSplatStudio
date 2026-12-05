"""One FastAPI process: Gradio UI at /, SuperSplat editor at /editor/, our API at /api/."""
import json
import uuid
from pathlib import Path

import gradio as gr
import numpy as np
from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles

from samsplat import sam, scene, segment

here = Path(__file__).parent
editor_dir = here.parent / "editor-dist"

app = FastAPI(title="SAMSplat Studio")


# ---- API (used by the editor iframe) ----
def get_scene(scene_id):
    if scene_id not in scene.scenes:
        raise HTTPException(404, f"Unknown scene {scene_id}")
    return scene.scenes[scene_id]


@app.get("/api/scenes/{scene_id}/room.ply")
def room_ply(scene_id: str):
    return FileResponse(get_scene(scene_id)["dir"] / "room.ply")


@app.get("/api/scenes/{scene_id}/labels.bin")
def labels_bin(scene_id: str):
    labels = get_scene(scene_id)["labels"]
    if labels is None:
        raise HTTPException(404, "This scene has no labels.")
    return Response(labels.astype("<i4").tobytes(), media_type="application/octet-stream")


@app.get("/api/furniture/{furniture_id}.ply")
def furniture_ply(furniture_id: str):
    if furniture_id not in scene.furniture:
        raise HTTPException(404, f"Unknown furniture {furniture_id}")
    return FileResponse(scene.furniture[furniture_id]["path"])


@app.post("/api/scenes/{scene_id}/export")
async def export_scene(scene_id: str, ply: UploadFile, provenance: UploadFile, manifest: str = Form()):
    get_scene(scene_id)
    try:
        rows = np.frombuffer(await provenance.read(), "<i4").reshape(-1, 2)
        result = scene.export(scene_id, await ply.read(), rows, json.loads(manifest))
    except (ValueError, KeyError, TypeError) as e:
        raise HTTPException(400, f"Export rejected: {e}")
    return {"exportId": result["id"], "rows": result["rows"], "warnings": result["warnings"]}


# ---- UI ----
CSS = """
#samsplat-editor-frame { width: 100%; height: calc(100vh - 96px); min-height: 520px; display: block;
  border: 1px solid #888; border-radius: 6px; background: #1b1b1b; }
.samsplat-panel { max-height: calc(100vh - 96px); overflow-y: auto; gap: 6px !important;
  flex-wrap: nowrap !important; flex-direction: column !important; }
.samsplat-panel > * { flex-shrink: 0 !important; }
"""
IFRAME = '<iframe id="samsplat-editor-frame" src="/editor/" allow="fullscreen; clipboard-read; clipboard-write"></iframe>'

# Gradio runs each js= step in the browser, then feeds the list it returns to the Python function.
# `res` is a hidden textbox that receives the editor's answer as a JSON string. (A .then() after a
# js-only event never fires in Gradio 5.50, so every editor call is a Python event with a js step.)
JS_LOAD = "async (res, scene) => [await SAMSplat.run('loadScene', JSON.parse(scene)), scene]"
JS_SELECT = "async (res, ids) => [await SAMSplat.run('selectSegments', {ids}), ids]"
JS_EXPAND = "async (res) => [await SAMSplat.run('selectionSegments')]"
JS_REMOVE = "async (res) => [await SAMSplat.run('removeSelection')]"
JS_UNDO = "async (res) => [await SAMSplat.run('undoRemoval')]"
JS_IMPORT = "async (res, furn) => [await SAMSplat.run('importFurniture', JSON.parse(furn)), furn]"
JS_EXPORT = "async (res) => [await SAMSplat.run('exportScene')]"
JS_STATUS = """() => [JSON.stringify({ready: !!window.SAMSplat && SAMSplat.isReady(), lost: !!window.SAMSplat && SAMSplat.lostScene(),
  status: window.SAMSplat && SAMSplat.status(), webgpu: !!navigator.gpu, secure: window.isSecureContext})]"""


def answer(res):
    """Parse the editor's answer (from SAMSplat.run), raising it as a Gradio error if it failed."""
    try:
        d = json.loads(res)
    except ValueError:
        raise gr.Error("No answer from the editor. Is the page fully loaded?")
    if not d["ok"]:
        raise gr.Error(d["error"])
    return d["result"]


def load(room, labels, names):
    if not room:
        raise gr.Error("Choose a room PLY file first.")
    try:
        s = scene.add_scene(room, labels, names, Path(room).stem)
    except Exception as e:
        raise gr.Error(str(e))
    if not labels:
        gr.Info("Scene loaded without segments. Use step 2 to find furniture; SuperSplat's own tools still work.")
    base = f"/api/scenes/{s['id']}"
    info = {"sceneId": s["id"], "roomUrl": base + "/room.ply", "name": s["name"],
            "labelsUrl": base + "/labels.bin" if labels else None}
    choices = [(f"{name} · id {i} · {count:,}", i) for i, name, count in s["segments"]]
    return json.dumps(info), gr.update(choices=choices, value=[])


def loaded(res, scene_info):
    gr.Info(f"Loaded {answer(res)['count']:,} Gaussians.")

N_VIEWS = 40  # camera views SAM 3 looks at; fixed, no UI control


def auto_segment(room, prompts, up, progress=gr.Progress()):
    if not room:
        raise gr.Error("Choose a room PLY file first.")
    texts = [p.strip() for p in prompts.split(",") if p.strip()]
    if not texts:
        raise gr.Error("Enter at least one object name, e.g. couch, chair, table.")
    try:
        labels, names, _ = segment.segment_splat(
            room, texts, N_VIEWS, up=segment.UP_AXES[up], progress=progress)
    except Exception as e:
        raise gr.Error(f"Segmentation failed: {e}")
    if not (labels >= 0).any():
        gr.Warning("Nothing found. Try other object names, or change the Up axis.")
        return None, None, "Nothing found."
    lp, npth = segment.save_result(labels, names)
    return lp, npth, f"Found {int(np.unique(labels[labels >= 0]).size)} segments. Loading the scene..."


def clear_labels():
    """A different room was chosen: drop the old labels and segment list."""
    return None, None, gr.update(choices=[], value=[])


def reset(confirm, scene_info):
    if not scene_info:
        raise gr.Error("Load a scene first.")
    if not confirm:
        raise gr.Error("Tick 'Confirm: discard all edits' first.")
    return [], False


def selected(res, ids):
    answer(res)  # the status panel shows the selection count


def expanded(res):
    ids = answer(res)["ids"]
    if not ids:
        gr.Info("No labelled segment is selected in the editor.")
    return ids


def removed(res):
    r = answer(res)
    gr.Info(f"Removed {r['removed']:,} Gaussians ({r['remaining']:,} remain).")
    return []


def undone(res):
    gr.Info(f"Restored {answer(res)['restored']:,} Gaussians.")


def photo_uploaded(path):
    if not path:
        return None, None
    try:
        image = sam.load_photo(path)
    except Exception as e:
        raise gr.Error(f"Could not open the photo: {e}")
    return {"image": image, "mask": None, "box": None, "points": [], "labels": []}, image


def segment_photo(photo, prompt):
    if not photo:
        raise gr.Error("Upload a furniture photo first.")
    if not prompt.strip():
        raise gr.Error("Type what the object is, e.g. chair.")
    mask = sam.text_mask(photo["image"], prompt.strip())
    if mask is None:
        raise gr.Error(f"SAM 3 found no '{prompt.strip()}'. Try another word, or click on the object instead.")
    ys, xs = np.nonzero(mask)
    photo = {**photo, "mask": mask, "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
             "points": [], "labels": []}  # a new text mask starts a new round of clicks
    return photo, sam.overlay(photo["image"], mask, [], [])


def photo_clicked(photo, mode, evt: gr.SelectData):
    if not photo:
        raise gr.Error("Upload a furniture photo first.")
    points = photo["points"] + [[int(evt.index[0]), int(evt.index[1])]]
    labels = photo["labels"] + [1 if mode == "add" else 0]
    mask = sam.click_mask(photo["image"], points, labels, photo["box"])
    photo = {**photo, "mask": mask, "points": points, "labels": labels}
    return photo, sam.overlay(photo["image"], mask, points, labels)


def add_furniture(ply, name, segment, scene_info):
    """Register a furniture PLY with the backend; returns what the editor needs to import it."""
    segment = segment.strip()
    if segment and not segment.lstrip("-").isdigit():
        raise gr.Error("The segment id must be a whole number (or empty).")
    try:
        f = scene.add_furniture(json.loads(scene_info)["sceneId"], ply, name, int(segment) if segment else None)
    except Exception as e:
        raise gr.Error(str(e))
    return json.dumps({"furnitureId": f["id"], "url": f"/api/furniture/{f['id']}.ply", "name": f["name"]})


def furniture_from_photo(photo, prompt, segment, scene_info):
    if not scene_info:
        raise gr.Error("Load a scene first.")
    if not photo or photo["mask"] is None or not photo["mask"].any():
        raise gr.Error("Make a mask first: type what the object is and press Segment, or click on it.")
    try:
        ply = sam.generate_splat(photo["image"], photo["mask"], scene.data_dir() / "photos" / uuid.uuid4().hex[:12])
    except Exception as e:
        raise gr.Error(str(e))
    return add_furniture(ply, prompt.strip() or "furniture", segment, scene_info), gr.skip()


def furniture_from_ply(path, segment, scene_info):
    if not scene_info:
        raise gr.Error("Load a scene first.")
    if not path:
        raise gr.Error("Choose a furniture PLY file first.")
    return add_furniture(path, Path(path).stem, segment, scene_info)


def imported(res, furn):
    gr.Info(f"Furniture imported ({answer(res)['count']:,} Gaussians). Position it with SuperSplat's move/rotate/scale tools.")


def exported(res):
    r = answer(res)
    for w in r["warnings"]:
        gr.Warning(w)
    folder = scene.data_dir() / "exports" / r["exportId"]
    return [str(folder / f) for f in ("scene.ply", "labels.npy", "manifest.json")]


def status_text(snap):
    s = json.loads(snap)
    if not s["ready"]:
        if not s["secure"]:
            why = "this page is not a secure context, so the browser hides WebGPU. Open it via http://127.0.0.1 or localhost."
        elif not s["webgpu"]:
            why = "this browser has no WebGPU (navigator.gpu). Use a current Chrome or Edge."
        else:
            why = "waiting for /editor/ (is it built? python scripts/build_editor.py)"
        return f"**Editor not ready:** {why}"
    st = s["status"]
    if not st or not st["room"]:
        if s.get("lost"):
            return "**The editor reloaded and lost the scene** (often the browser ran out of GPU memory). Click **Load scene** again."
        return "Editor ready. No scene loaded."
    room = st["room"]
    text = f"Room: {room['total']:,} Gaussians, {room['selected']:,} selected, {room['deleted']:,} removed."
    if st["furniture"]:
        text += " Furniture: " + ", ".join(f"{f['name']} ({f['total']:,})" for f in st["furniture"]) + "."
    if not st["labelsLoaded"]:
        text += "  \nNo segments yet: run step 2."
    return text


# ?v=<file time> makes browsers fetch bridge.js again whenever it changes, instead of using a stale cached copy
BRIDGE = f'<script src="/samsplat-static/bridge.js?v={int((here / "static" / "bridge.js").stat().st_mtime)}"></script>'

with gr.Blocks(title="SAMSplat Studio", head=BRIDGE, css=CSS) as demo:
    # Hidden textboxes carry browser-side values (gr.State is invisible to js steps).
    res = gr.Textbox(visible=False)
    scene_info = gr.Textbox(visible=False)
    furn_info = gr.Textbox(visible=False)
    snapshot = gr.Textbox(visible=False)
    photo = gr.State(None)  # furniture photo: {"image", "mask", "box", "points", "labels"}

    with gr.Row(equal_height=False):
        with gr.Column(scale=3, min_width=480):
            gr.HTML(IFRAME)
        with gr.Column(scale=1, min_width=340, elem_classes="samsplat-panel"):
            status = gr.Markdown("Starting...")

            with gr.Accordion("1. Load room", open=True):
                room_f = gr.File(label="Room PLY (3D Gaussian splat)", height=116, file_types=[".ply"], type="filepath")
                load_btn = gr.Button("Load scene", variant="primary")
                # filled in by the segmentation step, not by the user
                labels_f = gr.File(visible=False, type="filepath")
                names_f = gr.File(visible=False, type="filepath")

            with gr.Accordion("2. Segment furniture", open=True):
                prompts_tb = gr.Textbox(label="Objects to find (comma-separated)", value="couch, chair, table, bed")
                up_dd = gr.Dropdown(list(segment.UP_AXES), value="+Z", label="Up axis")
                auto_btn = gr.Button("Segment with SAM 3", variant="primary")
                # visible on purpose: Gradio draws the progress bar on a visible output
                seg_status = gr.Textbox(label="Segmentation status", interactive=False, lines=1,
                                        placeholder="Idle. Progress shows here while SAM 3 runs.")

            with gr.Accordion("3. Edit segments", open=True):
                segments = gr.CheckboxGroup(label="Segments", choices=[])
                with gr.Row():
                    clear_btn = gr.Button("Clear", size="sm")
                    expand_btn = gr.Button("Expand editor selection", size="sm")
                with gr.Row():
                    remove_btn = gr.Button("Delete selected", variant="stop")
                    undo_btn = gr.Button("Undo deletion")
                confirm = gr.Checkbox(label="Confirm: discard all edits")
                reset_btn = gr.Button("Reset to original", size="sm")

            with gr.Accordion("4. Add furniture", open=True):
                # a Textbox, not gr.Number: an empty Number is sent as 0, which would label furniture as segment 0
                furn_seg = gr.Textbox(label="Segment id for new furniture (optional)", placeholder="e.g. 7; empty = none")
                with gr.Tab("From PLY"):
                    ply_f = gr.File(label="Furniture PLY (3D Gaussian splat)", height=116, file_types=[".ply"], type="filepath")
                    ply_btn = gr.Button("Import furniture")
                with gr.Tab("From photo"):
                    photo_f = gr.File(label="Furniture photo (png, jpeg, heic...)", height=116, type="filepath",
                                      file_types=["image", ".heic", ".heif"])
                    prompt = gr.Textbox(label="What is it?", placeholder="e.g. chair")
                    segment_btn = gr.Button("Segment", size="sm")
                    click_mode = gr.Radio(["add", "remove"], value="add", label="Clicking on the photo will")
                    photo_view = gr.Image(label="Mask (click to refine)", interactive=False, type="pil", elem_id="samsplat-photo")
                    photo_btn = gr.Button("Generate 3D furniture and import (takes minutes)")

            with gr.Accordion("5. Export", open=True):
                export_btn = gr.Button("Export scene", variant="primary")
                files = gr.File(label="Exported files", file_count="multiple", interactive=False)

    room_f.change(clear_labels, None, [labels_f, names_f, segments])
    load_btn.click(load, [room_f, labels_f, names_f], [scene_info, segments]).success(
        loaded, [res, scene_info], None, js=JS_LOAD)
    auto_btn.click(auto_segment, [room_f, prompts_tb, up_dd], [labels_f, names_f, seg_status],
                   show_progress="full", show_progress_on=seg_status).success(
        load, [room_f, labels_f, names_f], [scene_info, segments]).success(
        loaded, [res, scene_info], None, js=JS_LOAD)
    reset_btn.click(reset, [confirm, scene_info], [segments, confirm]).success(
        loaded, [res, scene_info], None, js=JS_LOAD)
    segments.input(selected, [res, segments], None, js=JS_SELECT)
    clear_btn.click(lambda: [], None, segments).then(selected, [res, segments], None, js=JS_SELECT)
    expand_btn.click(expanded, [res], [segments], js=JS_EXPAND).then(
        selected, [res, segments], None, js=JS_SELECT)
    remove_btn.click(removed, [res], [segments], js=JS_REMOVE)
    undo_btn.click(undone, [res], None, js=JS_UNDO)
    photo_f.change(photo_uploaded, [photo_f], [photo, photo_view])
    segment_btn.click(segment_photo, [photo, prompt], [photo, photo_view])
    prompt.submit(segment_photo, [photo, prompt], [photo, photo_view])
    photo_view.select(photo_clicked, [photo, click_mode], [photo, photo_view])
    # photo_view is an output only so its spinner shows while SAM 3D runs
    photo_btn.click(furniture_from_photo, [photo, prompt, furn_seg, scene_info], [furn_info, photo_view]).success(
        imported, [res, furn_info], None, js=JS_IMPORT)
    ply_btn.click(furniture_from_ply, [ply_f, furn_seg, scene_info], [furn_info]).success(
        imported, [res, furn_info], None, js=JS_IMPORT)
    export_btn.click(exported, [res], [files], js=JS_EXPORT)
    gr.Timer(1.5).tick(status_text, [snapshot], [status], js=JS_STATUS, show_progress="hidden", queue=False)



# ---- mounts ----
if (editor_dir / "index.html").is_file():
    app.mount("/editor", StaticFiles(directory=editor_dir, html=True))
else:
    @app.get("/editor/{path:path}")
    def editor_missing(path: str = ""):
        return HTMLResponse("<h2>The editor is not built.</h2><p>Run <code>python scripts/build_editor.py</code>, then reload.</p>", 503)

# Gradio already serves its own fonts and assets from /static, so ours lives at /samsplat-static.
app.mount("/samsplat-static", StaticFiles(directory=here / "static"))
app = gr.mount_gradio_app(app, demo, path="/", ssr_mode=False, allowed_paths=[str(scene.data_dir())])