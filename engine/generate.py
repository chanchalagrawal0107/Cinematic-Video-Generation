"""ComfyUI client: run an API-format workflow from comfy_workflows/ with "$name" placeholders patched in.

ComfyUI is the local diffusion server (README §2). Swapping a model = editing a workflow JSON, not code.
"""
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import requests

COMFY = os.getenv("COMFY_URL", "http://127.0.0.1:8188")
WORKFLOWS = Path(__file__).resolve().parent.parent / "comfy_workflows"


def _patch(node, values):
    # Any input whose value is the string "$name" is replaced by values[name].
    for k, v in node["inputs"].items():
        if isinstance(v, str) and v.startswith("$"):
            name = v[1:]
            if name not in values:
                raise KeyError(f"workflow needs value for {v}")
            node["inputs"][k] = values[name]


def upload_image(path):
    """Copy a local image into ComfyUI's input folder; returns the name to use in LoadImage."""
    with open(path, "rb") as f:
        r = requests.post(f"{COMFY}/upload/image", files={"image": (Path(path).name, f)}, data={"overwrite": "true"})
    r.raise_for_status()
    return r.json()["name"]


def run(workflow, out_dir, timeout=3600, **values):
    """Queue workflow, wait, download every output file to out_dir. Returns (paths, seconds)."""
    graph = json.loads((WORKFLOWS / f"{workflow}.json").read_text(encoding="utf-8"))
    for node in graph.values():
        _patch(node, values)
    t0 = time.time()
    r = requests.post(f"{COMFY}/prompt", json={"prompt": graph, "client_id": uuid.uuid4().hex})
    if r.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected workflow: {r.text[:2000]}")
    pid = r.json()["prompt_id"]
    while True:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{workflow} exceeded {timeout}s")
        h = requests.get(f"{COMFY}/history/{pid}").json().get(pid)
        if h and h.get("status", {}).get("completed") is not None:
            break
        time.sleep(2)
    secs = time.time() - t0
    if h["status"].get("status_str") == "error":
        msgs = [m for m in h["status"].get("messages", []) if m[0] == "execution_error"]
        raise RuntimeError(f"{workflow} failed: {json.dumps(msgs)[:2000]}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for node_out in h["outputs"].values():
        for item in [x for v in node_out.values() if isinstance(v, list) for x in v if isinstance(x, dict) and "filename" in x]:
            data = requests.get(f"{COMFY}/view", params={k: item[k] for k in ("filename", "subfolder", "type")}).content
            p = out_dir / item["filename"]
            p.write_bytes(data)
            paths.append(p)
    return paths, secs


def frames_to_mp4(frames, out, fps):
    """Workflows save PNG frames (keeps the last frame for I2V chaining); this muxes them to H.264."""
    import subprocess
    frames = sorted(frames)
    lst = Path(out).with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(f).resolve().as_posix()}'\nduration {1 / fps}\n" for f in frames), encoding="utf-8")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-r", str(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(out)], check=True)
    lst.unlink()
    return Path(out)


def free():
    """Unload all models from VRAM (one GPU model at a time, README §0 rule 3)."""
    requests.post(f"{COMFY}/free", json={"unload_models": True, "free_memory": True})


# ---------- typed wrappers (README Phase 3 step 1) ----------

NEG = "blurry, distorted, low quality, watermark, text, deformed hands, extra fingers"
IMG_SIZE = {"16:9": (1024, 576), "9:16": (576, 1024), "1:1": (1024, 1024)}  # SDXL-native buckets
VID_SIZE = {"16:9": (832, 480), "9:16": (480, 832), "1:1": (640, 640)}     # Wan needs multiples of 32, ~480p fits 6 GB
REALISM_NEG = "cartoon, illustration, painting, anime, 3d render, cgi"
MOTION = {"low": "subtle natural motion, slow steady camera", "medium": "natural motion, smooth camera movement",
          "high": "dynamic motion, fast camera movement"}  # Wan has no motion knob; it is steered by the prompt


def negative(scene_neg, style=""):
    """Scene negative + the generic one (the LLM's list never covers artifacts) + anti-cartoon terms for realism styles."""
    return ", ".join(x for x in (scene_neg, NEG, REALISM_NEG if "real" in style.lower() else "") if x)


def t2i(prompt, out, neg=NEG, seed=0, w=1024, h=576):
    """SDXL text → image, saved at out (png)."""
    out = Path(out)
    paths, _ = run("t2i_sdxl", out.parent, prompt=prompt, negative=neg, seed=seed, width=w, height=h, prefix=out.stem)
    return paths[0].replace(out)


def t2i_ref(prompt, ref_img, out, neg=NEG, seed=0, w=1024, h=576, weight=0.6, start_at=0.2, end_at=1.0):
    """SDXL + IP-Adapter Plus: text → image that keeps the identity/clothing of ref_img.
    start_at > 0 lets the text prompt lay out the composition before the reference is applied."""
    out = Path(out)
    paths, _ = run("t2i_ipadapter", out.parent, prompt=prompt, negative=neg, seed=seed, width=w, height=h,
                   image=upload_image(ref_img), weight=weight, start_at=start_at, end_at=end_at, prefix=out.stem)
    return paths[0].replace(out)


def _clip(workflow, out, fps, **values):
    out = Path(out)
    fdir = out.with_name(out.stem + "_frames")
    shutil.rmtree(fdir, ignore_errors=True)  # a regenerated clip must not mix with old frames
    frames, _ = run(workflow, fdir, prefix=out.stem, **values)
    return frames_to_mp4(frames, out, fps)


def t2v(prompt, out, neg=NEG, seed=0, frames=49, w=832, h=480, steps=30):
    """Wan2.1 T2V-1.3B, 16 fps → out (mp4). frames must be 4n+1."""
    return _clip("t2v_wan21", out, 16, prompt=prompt, negative=neg, seed=seed, frames=frames, width=w, height=h, steps=steps)


def i2v(image, prompt, out, frames=49, motion="low", neg=NEG, seed=0, w=832, h=480, steps=20):
    """Wan2.2 TI2V-5B (GGUF Q4), 24 fps, animating image → out (mp4). frames must be 4n+1."""
    return _clip("i2v_wan22", out, 24, image=upload_image(image), prompt=f"{prompt.rstrip('. ')}. {MOTION[motion]}.",
                 negative=neg, seed=seed, frames=frames, width=w, height=h, steps=steps)


def last_frame(clip):
    """Last PNG frame of a clip made by t2v/i2v (start image for the next chained I2V clip)."""
    return sorted(Path(clip).with_name(Path(clip).stem + "_frames").glob("*.png"))[-1]


# ---------- character consistency (README Phase 3 step 2) ----------

REF_PROMPT = ("full body character reference photo of {bible}, standing upright facing the camera, neutral expression, "
              "arms relaxed at sides, plain light grey studio background, soft even lighting, sharp focus, photorealistic")
REF_NEG = NEG + ", multiple people, cropped body, props, busy background"


def make_reference(char, job_dir, n=4):
    """Reference image from the bible: n SDXL candidates (seeds seed..seed+n-1); keeps the one SigLIP rates closest
    to the bible text. Sets char.reference_image; returns the candidates' scores."""
    from engine import retrieve
    job_dir = Path(job_dir)
    cands = [t2i(REF_PROMPT.format(bible=char.bible), job_dir / "ref" / f"{char.id}_{i}.png", REF_NEG, char.seed + i,
                 1024, 1024) for i in range(n)]  # square: CLIP-vision centre-crops, a portrait would lose head/feet
    free()
    scores = retrieve.siglip_scores(cands, char.bible)
    best = job_dir / f"char_{char.id}.png"
    shutil.copy(cands[scores.index(max(scores))], best)
    char.reference_image = str(best)
    return scores


def keyframe(prompt, cast, out, neg=NEG, seed=0, w=1024, h=576, weight=0.6, start_at=0.2):
    """Scene keyframe. cast = the scene's characters that have a reference image.
    One → IP-Adapter from it (identity kept). Two or more → plain SDXL: one reference applies to the whole frame and
    turns everyone into that character (measured: a grandfather drawn as a second copy of the girl), and per-character
    masks are roadmap. Every character's bible is in the prompt either way, so clothing still carries over."""
    if len(cast) == 1:
        return t2i_ref(prompt, cast[0].reference_image, out, neg, seed, w, h, weight, start_at)
    return t2i(prompt, out, neg, seed, w, h)


def ensure_reference(c, job_dir, timings):
    """Use outputs/<job>/char_<id>.png (made earlier, or hand-picked from ref/ to override SigLIP), else make it."""
    if (Path(job_dir) / f"char_{c.id}.png").exists():
        c.reference_image = str(Path(job_dir) / f"char_{c.id}.png")
    if not (c.reference_image and Path(c.reference_image).exists()):
        t0 = time.time()
        make_reference(c, job_dir)
        timings[f"reference_{c.id}"] = round(time.time() - t0, 1)


def chain_plan(scenes, chars, chain="auto"):
    """[(scene, chained)] for scenes showing a recurring character; see character_scenes for the chain rule."""
    plan, prev = [], None
    for s in scenes:
        if not any(c in chars for c in s.characters):
            prev = prev if chain == "all" else None  # "auto" chains only directly consecutive scenes
            continue
        plan.append((s, prev is not None and (chain == "all" or (s.location == prev.location and s.characters == prev.characters))))
        prev = s
    return plan


def character_scenes(sb, job_dir, frames=49, motion="low", chain="auto", weight=0.6, start_at=0.2, ids=None):
    """Every scene with a recurring character → keyframe (SDXL + IP-Adapter from the character reference, same bible
    and seed family) → low-motion I2V clip. Fills the scene's asset fields; returns {step: seconds}.
    start_at 0.2: from step 0 IP-Adapter copies the reference photo itself (studio backdrop, pose) instead of the scene.

    chain="auto": a scene that directly follows one with the same location and cast starts from that clip's last
    frame instead of a new keyframe (continuity). chain="all": every character scene after the first does
    (README fallback when IP-Adapter drifts). ids: render only these scenes (the others keep their clips).
    """
    job_dir = Path(job_dir)
    chars = {c.id: c for c in sb.characters}
    timings = {}
    plan = chain_plan(sb.scenes, chars, chain)
    todo = [(s, ch) for s, ch in plan if ids is None or s.id in ids]
    seed = {s.id: s.seed if s.seed is not None else chars[next(c for c in s.characters if c in chars)].seed + sb.scenes.index(s)
            for s, _ in plan}
    neg = {s.id: negative(s.negative_prompt, sb.style) for s, _ in plan}

    for cid in dict.fromkeys(c for s, _ in todo for c in s.characters if c in chars):
        ensure_reference(chars[cid], job_dir, timings)

    # Two passes so each model loads once: all keyframes (SDXL), then all clips (Wan).
    w, h = IMG_SIZE[sb.aspect_ratio]
    keyframes = {}
    for s, chained in todo:
        if chained:
            continue
        t0 = time.time()
        keyframes[s.id] = keyframe(s.prompt, [chars[c] for c in s.characters if c in chars], job_dir / f"keyframe_{s.id}.png",
                                   neg[s.id], seed[s.id], w, h, weight, start_at)
        timings[f"keyframe_{s.id}"] = round(time.time() - t0, 1)
    free()

    vw, vh = VID_SIZE[sb.aspect_ratio]
    clip = None
    for s, chained in plan:
        if ids is not None and s.id not in ids:  # kept as is; still the chain source for the next scene
            clip = s.asset_path and Path(s.asset_path)
            continue
        t0 = time.time()
        clip = i2v(last_frame(clip) if chained else keyframes[s.id], s.prompt, job_dir / "clips" / f"{s.id}.mp4", frames,
                   motion, neg[s.id], seed[s.id], vw, vh)
        timings[f"i2v_{s.id}"] = round(time.time() - t0, 1)
        s.asset_path, s.source_type = str(clip), "ai_image_i2v"
        s.provider = "sdxl-1.0+ip-adapter-plus -> wan2.2-ti2v-5b-q4" + (" (chained from previous clip)" if chained else "")
        s.license = "AI-generated (SDXL OpenRAIL++, Wan2.2 Apache-2.0)"
    free()
    return timings


def render_missing(sb, job_dir, ids=None):
    """Render every AI-routed scene without a visual on disk (or the scenes in ids): SDXL stills for Ken Burns, then
    keyframe→I2V for character scenes, then Wan2.1 T2V. Grouped by model so each one loads once. Returns {step: seconds}."""
    import zlib
    job_dir, timings = Path(job_dir), {}
    todo = [s for s in sb.scenes if (s.source_type or "").startswith("ai")
            and (s.id in ids if ids is not None else not (s.asset_path and Path(s.asset_path).exists()))]
    seed = {s.id: s.seed if s.seed is not None else zlib.crc32(f"{sb.job_id}/{s.id}".encode()) % 2**31 for s in todo}
    from engine.router import recurring
    chars, rec = {c.id: c for c in sb.characters}, recurring(sb)
    for s in [s for s in todo if s.source_type == "ai_image_kenburns"]:
        out, neg, size = job_dir / "images" / f"{s.id}.png", negative(s.negative_prompt, sb.style), IMG_SIZE[sb.aspect_ratio]
        cast = [chars[c] for c in s.characters if c in rec]  # character scene: a reference keyframe keeps identity
        if len(cast) == 1:
            ensure_reference(cast[0], job_dir, timings)
        t0 = time.time()
        s.asset_path = str(keyframe(s.prompt, cast, out, neg, seed[s.id], *size))
        s.provider = "sdxl-1.0+ip-adapter-plus (Ken Burns)" if len(cast) == 1 else "sdxl-1.0 (Ken Burns)"
        s.license = "AI-generated (SDXL OpenRAIL++)"
        timings[f"t2i_{s.id}"] = round(time.time() - t0, 1)
    if i2v_ids := {s.id for s in todo if s.source_type == "ai_image_i2v"}:
        free()
        timings |= character_scenes(sb, job_dir, ids=i2v_ids)
    for s in [s for s in todo if s.source_type == "ai_video"]:
        t0 = time.time()
        s.asset_path = str(t2v(s.prompt, job_dir / "clips" / f"{s.id}.mp4", negative(s.negative_prompt, sb.style),
                               seed[s.id], 49, *VID_SIZE[sb.aspect_ratio]))
        s.provider, s.license = "wan2.1-t2v-1.3b", "AI-generated (Wan2.1 Apache-2.0)"
        timings[f"t2v_{s.id}"] = round(time.time() - t0, 1)
    if todo:
        free()
    return timings


if __name__ == "__main__":
    # Render all recurring-character scenes of storyboards: python -m engine.generate samples/storyboards/06_*.json
    import argparse
    from engine.schema import Storyboard
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboards", nargs="+")
    ap.add_argument("--frames", type=int, default=49)
    ap.add_argument("--chain", choices=["auto", "all"], default="auto")
    a = ap.parse_args()
    for f in a.storyboards:
        sb = Storyboard.model_validate_json(Path(f).read_text(encoding="utf-8"))
        job = Path(__file__).resolve().parent.parent / "outputs" / sb.job_id
        t = character_scenes(sb, job, a.frames, chain=a.chain)
        sb.timings_s.update(t)
        (job / "storyboard.json").write_text(sb.model_dump_json(indent=2), encoding="utf-8")
        print(sb.job_id, json.dumps(t))
