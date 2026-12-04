"""Phase 7: FastAPI (README §6 Phase 7). One GPU, so one worker thread runs every task in FIFO order (queue.Queue).

Long runs (POST /jobs, scene regeneration, compose) return a job id at once: poll GET /jobs/{id} for status, stage and
progress %. Single steps (/analyze, /storyboard, /generate/*, /media/search, /voice, /subtitles) go through the same
queue and answer when done; ?wait=false returns the task id instead. Files: GET /jobs/{id}/download/{file}.

Run: uvicorn api:app --port 8000 → http://localhost:8000/docs   (python app.py serves this API + the Gradio UI at /ui)
Auth: with API_KEY set in the environment, every route needs the header `X-API-Key: <API_KEY>` (docs/SERVER.md).
"""
import os
import queue
import re
import secrets
import threading
import time
import traceback
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Security, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from engine import analyze, compose, generate, pipeline, retrieve, router, subtitles, voice
from engine.schema import SourceType
from engine.analyze import CFG, LANGS

MAX_TEXT = 20_000  # characters; the long Sample 05 is ~2,500
ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
STAGES = {"analyze": 10, "route_retrieve": 10, "render": 55, "qa": 5, "voice": 5, "voice_qa": 5, "compose": 10}  # % of a run
Aspect = Literal["16:9", "9:16", "1:1"]
Lang = Literal[tuple(LANGS)]
API_KEY = os.getenv("API_KEY")  # unset = open (local use); a server must set it (app.py refuses a public bind without)


def check_key(key: Optional[str] = Security(APIKeyHeader(name="X-API-Key", auto_error=False))):
    if API_KEY and not secrets.compare_digest((key or "").encode(), API_KEY.encode()):
        raise HTTPException(401, "missing or wrong X-API-Key header")


app = FastAPI(title="Grids AI Cinematic Engine", version="0.2",
              dependencies=[Security(check_key)],
              description=f"Text in {', '.join(v['name'] for v in LANGS.values())} → cinematic MP4 (storyboard, stock + local AI visuals, voice, subtitles). "
                          "Every GPU step runs on one FIFO worker. Integrate from Laravel, Next.js or mobile over plain HTTP + JSON.")


# ---------- the single GPU worker ----------

class Task:
    def __init__(self, tid, kind, fn):
        self.id, self.kind, self.fn = tid, kind, fn
        self.status, self.stage, self.progress, self.result, self.error = "queued", None, 0, None, None
        self.done, self.created = threading.Event(), time.time()


TASKS: dict[str, Task] = {}  # latest task per id (a job id is reused by its regenerate / compose tasks)
Q: "queue.Queue[Task]" = queue.Queue()


def _worker():
    while True:
        t = Q.get()
        t.status = "running"
        try:
            t.result, t.status, t.progress = t.fn(), "done", 100
        except Exception as e:  # report it on the task; the worker must survive
            t.status, t.error = "failed", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            t.done.set()


threading.Thread(target=_worker, daemon=True, name="gpu-worker").start()


def _on_stage(job_id, stage):
    t = TASKS.get(job_id)
    if not t:
        return
    t.stage = stage
    base = "compose" if stage.startswith("compose") else "render" if stage.startswith("regenerate") else stage
    if base in STAGES:
        keys = list(STAGES)
        t.progress = max(t.progress, sum(STAGES[k] for k in keys[:keys.index(base)]))


pipeline.on_stage = _on_stage


def submit(kind, fn, tid=None):
    tid = tid or new_id(kind)
    if (old := TASKS.get(tid)) and old.status in ("queued", "running"):
        raise HTTPException(409, f"{tid} already has a {old.kind} task {old.status}")
    TASKS[tid] = t = Task(tid, kind, fn)
    Q.put(t)
    return t


def new_id(kind):
    return f"{kind}_{uuid.uuid4().hex[:8]}"


def answer(t, wait):
    """Single-step endpoints: block until the worker finishes the task (or return its id with ?wait=false)."""
    if not wait:
        return {"task_id": t.id, "status_url": f"/jobs/{t.id}"}
    t.done.wait()
    if t.status == "failed":
        raise HTTPException(500, t.error)
    return t.result


def job_dir(job_id, must_exist=True):
    if not ID.match(job_id):
        raise HTTPException(400, "job id: 1-64 characters of A-Z a-z 0-9 _ -")
    d = pipeline.job_dir(job_id)
    if must_exist and not d.is_dir():
        raise HTTPException(404, f"no job {job_id}")
    return d


def url(job_id, path):
    return f"/jobs/{job_id}/download/{Path(path).resolve().relative_to(pipeline.job_dir(job_id).resolve()).as_posix()}"


# ---------- request bodies ----------

class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT, description="source text in any config.yaml language")


class StoryboardIn(TextIn):
    job_id: Optional[str] = Field(None, description="reuse to resume a job; default: a new id")
    style: str = Field("cinematic realism", max_length=100)
    aspect_ratio: Aspect = "16:9"
    target_s: Optional[float] = Field(None, ge=5, le=600, description="desired length; default = narration length")
    language: Optional[Lang] = Field(None, description="narration + subtitle language; default: detected from the text")


class JobIn(StoryboardIn):
    mode: Optional[Literal[router.MODES]] = Field(None, description="default: config.yaml mode (hybrid)")
    exports: list[Aspect] = Field([], description="extra aspect ratios (centre crops)")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="narration speed")
    fresh: bool = Field(False, description="new storyboard even if the job exists")


class RegenerateIn(BaseModel):
    prompt: Optional[str] = Field(None, max_length=2000)
    negative_prompt: Optional[str] = Field(None, max_length=1000)
    description: Optional[str] = Field(None, max_length=500)
    search_queries: Optional[list[str]] = Field(None, max_length=5)
    source_type: Optional[SourceType] = None
    seed: Optional[int] = None
    narration: Optional[str] = Field(None, max_length=2000, description="re-voices the scene; its subtitles follow")
    visual: bool = Field(True, description="false = voice only")


class ComposeIn(BaseModel):
    aspects: list[Aspect] = Field([], description="default: the storyboard's aspect ratio")


class ImageIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    negative: str = Field(generate.NEG, max_length=1000)
    seed: int = 0
    aspect_ratio: Aspect = "16:9"


class T2VIn(ImageIn):
    frames: int = Field(49, ge=9, le=81, description="4n+1; 49 frames = 3 s at 16 fps (~10 min on the RTX 3050)")


class SearchIn(BaseModel):
    description: str = Field(min_length=1, max_length=500, description="what the shot shows")
    prompt: str = Field("", max_length=2000, description="full visual prompt (scored together with the description)")
    search_queries: list[str] = Field(min_length=1, max_length=5)
    aspect_ratio: Aspect = "16:9"
    n: int = Field(10, ge=1, le=20, description="results per provider per query")


class VoiceIn(TextIn):
    language: Optional[Lang] = Field(None, description="default: detected from the text")
    speed: float = Field(1.0, ge=0.5, le=2.0)


class SubtitlesIn(BaseModel):
    job_id: str


# ---------- jobs ----------

@app.get("/", tags=["jobs"])
def health():
    return {"status": "ok", "queued": Q.qsize(), "running": [t.id for t in TASKS.values() if t.status == "running"],
            "docs": "/docs", "ui": "/ui"}


@app.post("/jobs", status_code=202, tags=["jobs"])
def create_job(req: JobIn):
    """Full run: analyze → route → render → QA → voice → subtitles → compose. Poll GET /jobs/{job_id}."""
    jid = req.job_id or new_id("job")
    job_dir(jid, must_exist=False)
    submit("job", lambda: [url(jid, p) for p in pipeline.run(req.text, jid, req.style, req.aspect_ratio, req.mode,
                                                                req.target_s, req.exports, req.fresh, req.speed,
                                                                req.language)], jid)
    return {"job_id": jid, "status_url": f"/jobs/{jid}"}


@app.get("/jobs/{job_id}", tags=["jobs"])
def job_status(job_id: str):
    """Status (queued / running / done / failed), current stage, progress %, files, per-stage timings, scenes."""
    d, t = job_dir(job_id, must_exist=False), TASKS.get(job_id)
    if not t and not d.is_dir():
        raise HTTPException(404, f"no job {job_id}")
    out = {"job_id": job_id, "kind": t and t.kind, "status": t.status if t else "done" if list(d.glob("final_*.mp4")) else "idle",
           "stage": t and t.stage, "progress": t.progress if t else None, "error": t and t.error,
           "queue_position": next((i + 1 for i, q in enumerate(list(Q.queue)) if q.id == job_id), None),
           "result": t and t.result}
    if d.is_dir():
        out["files"] = [url(job_id, p) for p in sorted(d.iterdir()) if p.is_file()]
    if (d / "storyboard.json").exists():
        sb = pipeline.load(job_id)
        out["duration_s"], out["timings_s"], out["narration_wer"] = round(sum(s.duration_s for s in sb.scenes), 2), sb.timings_s, sb.narration_wer
        out["scenes"] = [{"id": s.id, "narration": s.narration, "duration_s": s.duration_s, "source_type": s.source_type,
                          "label": s.source_type and compose.label(s), "provider": s.provider, "license": s.license,
                          "qa_score": s.qa_score, "qa_passed": s.qa_passed, "route_reason": s.route_reason} for s in sb.scenes]
    return out


@app.post("/jobs/{job_id}/scenes/{scene_id}/regenerate", status_code=202, tags=["jobs"])
def regenerate(job_id: str, scene_id: str, req: RegenerateIn):
    """Redo one scene (new seed or next stock pick; optional overrides), then re-compose. Other scenes are untouched."""
    d = job_dir(job_id)
    if not (d / "storyboard.json").exists() or scene_id not in {s.id for s in pipeline.load(job_id).scenes}:
        raise HTTPException(404, f"no scene {scene_id} in {job_id}")
    o = req.model_dump(exclude_none=True, exclude={"visual"})
    submit("regenerate", lambda: [url(job_id, p) for p in pipeline.regenerate_scene(job_id, scene_id, o, req.visual)], job_id)
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.post("/jobs/{job_id}/compose", status_code=202, tags=["jobs"])
def compose_job(job_id: str, req: ComposeIn):
    """Re-run QA → voice (if missing) → subtitles → composition, e.g. for extra aspect ratios."""
    if not (job_dir(job_id) / "storyboard.json").exists():
        raise HTTPException(404, f"{job_id} has no storyboard")

    def fn():
        sb = pipeline.load(job_id)
        return [url(job_id, p) for p in pipeline.finish(sb, req.aspects or [sb.aspect_ratio])]
    submit("compose", fn, job_id)
    return {"job_id": job_id, "status_url": f"/jobs/{job_id}"}


@app.get("/jobs/{job_id}/download/{file:path}", tags=["jobs"])
def download(job_id: str, file: str):
    d = job_dir(job_id).resolve()
    p = (d / file).resolve()
    if not (p.is_relative_to(d) and p.is_file()):  # no ../ escapes out of the job folder
        raise HTTPException(404, "no such file")
    return FileResponse(p, filename=p.name)


# ---------- single steps ----------

@app.post("/analyze", tags=["steps"])
def analyze_text(req: TextIn, wait: bool = True):
    """LLM call 1: semantic analysis + character bible (English values, original names kept)."""
    def fn():
        a, _ = analyze.analyze(req.text)
        analyze.unload()
        return a.model_dump()
    return answer(submit("analyze", fn), wait)


@app.post("/storyboard", tags=["steps"])
def make_storyboard(req: StoryboardIn, wait: bool = True):
    """Analysis + storyboard (scenes, verbatim narration, English prompts). Saved as job `job_id`: POST /jobs with the
    same job_id renders it."""
    jid = req.job_id or new_id("job")
    d = job_dir(jid, must_exist=False)

    def fn():
        sb = analyze.storyboard(req.text, jid, style=req.style, aspect_ratio=req.aspect_ratio, target_s=req.target_s,
                                language=req.language)
        d.mkdir(parents=True, exist_ok=True)
        pipeline.save(sb)
        return sb.model_dump()
    return answer(submit("storyboard", fn, jid), wait)


@app.post("/generate/image", tags=["steps"])
def generate_image(req: ImageIn, wait: bool = True):
    """SDXL text → image (1024×576 for 16:9)."""
    tid = new_id("image")

    def fn():
        p = generate.t2i(req.prompt, job_dir(tid, False) / "image.png", req.negative, req.seed, *generate.IMG_SIZE[req.aspect_ratio])
        generate.free()
        return {"file": url(tid, p)}
    return answer(submit("image", fn, tid), wait)


@app.post("/generate/t2v", tags=["steps"])
def generate_t2v(req: T2VIn, wait: bool = True):
    """Wan2.1 T2V-1.3B text → video (832×480, 16 fps). Slow: use ?wait=false and poll."""
    if req.frames % 4 != 1:
        raise HTTPException(422, "frames must be 4n+1")
    tid = new_id("t2v")

    def fn():
        p = generate.t2v(req.prompt, job_dir(tid, False) / "t2v.mp4", req.negative, req.seed, req.frames, *generate.VID_SIZE[req.aspect_ratio])
        generate.free()
        return {"file": url(tid, p)}
    return answer(submit("t2v", fn, tid), wait)


@app.post("/generate/i2v", tags=["steps"])
def generate_i2v(image: UploadFile = File(...), prompt: str = Form(..., max_length=2000), frames: int = Form(49, ge=9, le=121),
                 motion: Literal["low", "medium", "high"] = Form("low"), seed: int = Form(0),
                 aspect_ratio: Aspect = Form("16:9"), wait: bool = True):
    """Wan2.2 TI2V-5B image → video (24 fps). Slow: use ?wait=false and poll."""
    from PIL import Image
    if frames % 4 != 1:
        raise HTTPException(422, "frames must be 4n+1")
    tid = new_id("i2v")
    d = job_dir(tid, False)
    d.mkdir(parents=True)
    src = d / "input.png"
    try:
        Image.open(image.file).convert("RGB").save(src)  # re-encode: only a real image gets through
    except Exception:
        raise HTTPException(422, "image: not a readable image file")

    def fn():
        p = generate.i2v(src, prompt, d / "i2v.mp4", frames, motion, generate.NEG, seed, *generate.VID_SIZE[aspect_ratio])
        generate.free()
        return {"file": url(tid, p)}
    return answer(submit("i2v", fn, tid), wait)


@app.post("/media/search", tags=["steps"])
def media_search(req: SearchIn, wait: bool = True):
    """Stock search (keyword) → SigLIP semantic rerank against description + prompt. Best first; `filtered` = rejected as
    not real footage (game capture, map, chart…)."""
    def fn():
        pipeline.free_gpu()
        scene = SimpleNamespace(description=req.description, prompt=req.prompt or req.description, search_queries=req.search_queries)
        ranked = retrieve.rank(scene, req.aspect_ratio, (), req.n, CFG["allow_share_alike"])
        keep = ("key", "provider", "kind", "url", "title", "author", "license", "score", "filtered", "query", "rank")
        return [{**{k: c.get(k) for k in keep}, "license": c.get("license") or retrieve.LICENSES.get(c["provider"]),
                 "passes": c["score"] >= CFG["rerank_threshold"] and not c.get("filtered")} for c in ranked[:20]]
    return answer(submit("search", fn), wait)


@app.post("/voice", tags=["steps"])
def make_voice(req: VoiceIn, wait: bool = True):
    """TTS in the config.yaml voice for the language (Piper; Arabic with automatic tashkeel; Chatterbox for zh/ja/ko) → WAV."""
    tid = new_id("voice")

    def fn():
        lang = req.language or analyze.detect_language(req.text)
        p = job_dir(tid, False) / "voice.wav"
        secs = voice.synth(req.text, lang, p, req.speed)
        return {"language": lang, "seconds": round(secs, 2), "file": url(tid, p)}
    return answer(submit("voice", fn, tid), wait)


@app.post("/subtitles", tags=["steps"])
def make_subtitles(req: SubtitlesIn, wait: bool = True):
    """(Re)write SRT / VTT / ASS for a voiced job, timed to the spoken words."""
    d = job_dir(req.job_id)
    if not (d / "narration.wav").exists():
        raise HTTPException(409, f"{req.job_id} has no narration yet")

    def fn():
        return {"files": [url(req.job_id, p) for p in subtitles.write_all(pipeline.load(req.job_id), d)]}
    return answer(submit("subtitles", fn), wait)
