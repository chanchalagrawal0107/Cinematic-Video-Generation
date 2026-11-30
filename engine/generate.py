"""ComfyUI client: run an API-format workflow from comfy_workflows/ with "$name" placeholders patched in.

ComfyUI is the local diffusion server (README §2). Swapping a model = editing a workflow JSON, not code.
"""
import json
import os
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
