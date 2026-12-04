"""Phase 6: orchestration + CLI (README §6 Phase 6).

run(): analyze → route (stock search + SigLIP rerank) → render missing AI visuals → QA → voice + Whisper QA →
subtitles → compose. The job state is outputs/<job>/storyboard.json, saved after every stage, and each stage skips
work already on disk, so a crashed run resumes where it stopped. Stage times → outputs/<job>/timings.json.

regenerate_scene(): re-runs one scene's visual (new seed, or a new stock pick that excludes the current one) and/or
its voice, then re-composes. No other scene is re-rendered or re-voiced.

CLI: python -m engine.pipeline samples/inputs/01_fisherman_ar.txt [--export 9:16 1:1] [--mode hybrid] [--fresh]
     python -m engine.pipeline --regenerate 01_fisherman_ar S04 [--prompt "..."] [--source ai_video] [--seed 7]
     python -m engine.pipeline --regenerate 01_fisherman_ar S04 --narration "..." --voice-only
"""
import argparse
import json
import time
from pathlib import Path

import requests

from engine import analyze, compose, generate, retrieve, router, subtitles, voice
from engine.schema import Scene, Storyboard
from engine.voice import CFG, ROOT


def job_dir(job_id):
    return ROOT / "outputs" / job_id


def load(job_id):
    return Storyboard.model_validate_json((job_dir(job_id) / "storyboard.json").read_text(encoding="utf-8"))


def save(sb):
    job = job_dir(sb.job_id)
    (job / "storyboard.json").write_text(sb.model_dump_json(indent=2), encoding="utf-8")
    (job / "timings.json").write_text(json.dumps(sb.timings_s, indent=1), encoding="utf-8")


def on_stage(job_id, stage):
    """Called when a stage starts; the API replaces it to report job progress."""


def timed(sb, name, fn, *args, **kw):
    on_stage(sb.job_id, name)
    t0 = time.time()
    out = fn(*args, **kw)
    sb.timings_s[name] = round(time.time() - t0, 1)
    save(sb)
    print(f"[{sb.job_id}] {name}: {sb.timings_s[name]} s", flush=True)
    return out


def free_gpu():
    """SigLIP and Whisper share the 6 GB GPU with ComfyUI (README §0 rule 3)."""
    try:
        generate.free()
    except requests.RequestException:
        pass  # ComfyUI not running: nothing to free


def route(sb, mode=None, only=None):
    free_gpu()
    log = timed(sb, "route_retrieve", router.route, sb, mode, only=only)
    f = job_dir(sb.job_id) / "retrieval.json"
    old = json.loads(f.read_text(encoding="utf-8")) if only and f.exists() else {}
    f.write_text(json.dumps(old | log, indent=1, ensure_ascii=False), encoding="utf-8")


def finish(sb, aspects, voice_redo=None, speed=None):
    """QA → voice (if missing or redone) → subtitles → compose every aspect. Returns the MP4 paths."""
    job = job_dir(sb.job_id)
    failed = timed(sb, "qa", retrieve.qa, sb, CFG["rerank_threshold"], CFG["qa_threshold_ai"])
    if failed:
        print(f"[{sb.job_id}] QA below threshold (flagged for regeneration): {failed}")
    no_audio = any(s.narration and not (s.audio_path and Path(s.audio_path).exists()) for s in sb.scenes)
    if voice_redo or no_audio or not (job / "words.json").exists():
        timed(sb, "voice", voice.voice, sb, job, speed, redo=None if no_audio else voice_redo)
        timed(sb, "voice_qa", voice.qa, sb, job / "narration.wav")
        voice.free_whisper()
    subtitles.write_all(sb, job)
    return [timed(sb, f"compose_{a.replace(':', 'x')}", compose.compose, sb, job, a) for a in aspects]


def run(text, job_id, style="cinematic realism", aspect="16:9", mode=None, target_s=None, exports=(), fresh=False, speed=None,
        language=None):
    """Text → outputs/<job_id>/final_<aspect>.mp4 (+ exports), no manual steps. Returns the MP4 paths."""
    job = job_dir(job_id)
    job.mkdir(parents=True, exist_ok=True)
    if (job / "storyboard.json").exists() and not fresh:
        sb = load(job_id)
        print(f"[{job_id}] resuming from {job / 'storyboard.json'}")
    else:
        on_stage(job_id, "analyze")
        sb = analyze.storyboard(text, job_id, style=style, aspect_ratio=aspect, target_s=target_s, language=language)  # times itself
        save(sb)
    if any(s.source_type is None for s in sb.scenes):
        route(sb, mode)
    if steps := timed(sb, "render", generate.render_missing, sb, job):
        sb.timings_s |= steps
    return finish(sb, list(dict.fromkeys([sb.aspect_ratio, *exports])), speed=speed)


def regenerate_scene(job_id, scene_id, overrides=None, visual=True, aspects=None):
    """Redo one scene and re-compose. overrides: Scene fields (prompt, negative_prompt, description, search_queries,
    source_type, seed) plus "narration" (re-voices the scene; subtitles follow). Returns the MP4 paths."""
    sb = load(job_id)
    s = next(x for x in sb.scenes if x.id == scene_id)
    o = dict(overrides or {})
    narration = o.pop("narration", None)
    bad = set(o) - set(Scene.model_fields)
    if bad:
        raise ValueError(f"unknown scene fields: {bad}")
    for k, v in o.items():
        setattr(s, k, v)
    if narration is not None:
        s.narration = s.subtitle = narration
    if visual:
        if "seed" not in o:  # same prompt + same seed = the same picture
            s.seed = s.seed + 1 if s.seed is not None else int(time.time()) % 2**31
        stock = (s.source_type or "").startswith("stock")
        if stock and "source_type" not in o or o.get("source_type", "").startswith("stock"):
            route(sb, only={s.id})  # next-best stock pick; falls back to AI if none passes
        elif s.source_type.startswith("ai"):
            s.author = s.source_url = None  # forced from stock to AI: drop the stock credits
        if steps := timed(sb, f"regenerate_{s.id}", generate.render_missing, sb, job_dir(job_id), {s.id}):
            sb.timings_s |= steps
    return finish(sb, aspects or [sb.aspect_ratio], voice_redo={s.id} if narration is not None else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Text (any config.yaml language) → cinematic MP4")
    ap.add_argument("input", nargs="?", help="text file (job id = file name)")
    ap.add_argument("--language", choices=list(analyze.LANGS), help="default: detected from the text")
    ap.add_argument("--regenerate", nargs=2, metavar=("JOB", "SCENE"))
    ap.add_argument("--aspect", default="16:9", choices=list(compose.SIZE))
    ap.add_argument("--export", nargs="*", default=[], choices=list(compose.SIZE), help="extra aspect ratios")
    ap.add_argument("--mode", choices=router.MODES)
    ap.add_argument("--style", default="cinematic realism")
    ap.add_argument("--target", type=float, help="target seconds")
    ap.add_argument("--fresh", action="store_true", help="new storyboard even if the job exists (rendered files are overwritten)")
    ap.add_argument("--prompt")
    ap.add_argument("--source", choices=["stock_video", "stock_image", "ai_video", "ai_image_i2v", "ai_image_kenburns"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--narration")
    ap.add_argument("--voice-only", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.regenerate:
        o = {k: v for k, v in (("prompt", a.prompt), ("source_type", a.source), ("seed", a.seed), ("narration", a.narration)) if v is not None}
        outs = regenerate_scene(*a.regenerate, o, visual=not a.voice_only, aspects=[a.aspect, *a.export] if a.export else None)
    elif a.input:
        f = Path(a.input)
        outs = run(f.read_text(encoding="utf-8"), f.stem, a.style, a.aspect, a.mode, a.target, a.export, a.fresh, language=a.language)
    else:
        ap.error("give a text file or --regenerate JOB SCENE")
    for p in outs:
        print(f"→ {p} ({compose.seconds(p):.1f} s)")
    print(f"total {time.time() - t0:.0f} s")
