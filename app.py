"""Phase 7: Gradio UI (README §6 Phase 7), mounted on the FastAPI app so both share its single GPU worker.

Text (RTL) → style, aspect, mode, length, voice speed → progress → storyboard table, scene thumbnails with source
badges, final video + downloads. Any scene can be regenerated (optionally with a new prompt or source). Earlier jobs,
e.g. the pre-rendered AI samples, can be opened next to a live fast-demo run.

Run: python app.py → UI http://127.0.0.1:8000/ui · API docs http://127.0.0.1:8000/docs
Server: HOST=0.0.0.0 PORT=8000 API_KEY=... python app.py (the UI login is any user name + the API key; docs/SERVER.md)
"""
import os
import secrets
import time

import gradio as gr

import api
from engine import compose, pipeline, retrieve, router
from engine.analyze import CFG, LANGS, ROOT

STYLES = ["cinematic realism", "documentary", "historical drama", "educational", "nature documentary"]
SOURCES = ["keep", "stock_video", "stock_image", "ai_video", "ai_image_i2v", "ai_image_kenburns"]


def jobs():
    return sorted((d.name for d in (ROOT / "outputs").iterdir() if (d / "storyboard.json").exists()), reverse=True)


def thumb(s):
    try:
        img = retrieve.frame_at(s.asset_path, 0.5) if s.source_type in compose.VIDEO else s.asset_path
    except Exception:  # unreadable asset: the table still shows the scene
        return None
    return img, f"{s.id} · {compose.label(s)}" + ("" if s.qa_passed is not False else " · QA ⚠")


def view(job_id):
    """Everything the page shows for a job: video, files, table, gallery, scene choices."""
    if not job_id or not (pipeline.job_dir(job_id) / "storyboard.json").exists():
        return None, [], [], [], gr.update(choices=[], value=None)
    d, sb = pipeline.job_dir(job_id), pipeline.load(job_id)
    final = d / f"final_{sb.aspect_ratio.replace(':', 'x')}.mp4"
    files = [str(p) for p in sorted(d.glob("final_*.mp4")) + [d / f for f in ("subs.srt", "subs.vtt", "narration.wav", "storyboard.json")]
             if p.exists()]
    rows = [[s.id, s.duration_s, s.narration, s.source_type or "", s.qa_score, "✓" if s.qa_passed else "" if s.qa_passed is None else "⚠",
             s.route_reason or ""] for s in sb.scenes]
    gallery = [t for s in sb.scenes if s.asset_path and (t := thumb(s))]
    ids = [s.id for s in sb.scenes]
    return str(final) if final.exists() else None, files, rows, gallery, gr.update(choices=ids, value=ids[0])


def status(t):
    pos = next((i + 1 for i, q in enumerate(list(api.Q.queue)) if q is t), None)
    line = f"**{t.id}** · {t.kind} · **{t.status}**" + (f" · stage `{t.stage}`" if t.stage else "") + f" · {t.progress}%"
    line += f" · queue position {pos}" if pos else ""
    line += f" · {time.time() - t.created:.0f} s"
    return line + (f"\n\n❌ {t.error}" if t.error else "")


def follow(t):
    """Stream a task's progress, then show the job."""
    while not t.done.wait(2):
        yield (status(t), t.id, *[gr.skip()] * 5)
    yield (status(t), t.id, *view(t.id))


def run_job(text, language, style, aspect, mode, target, speed):
    if not text.strip():
        raise gr.Error("Enter a text first.")
    jid = f"ui_{time.strftime('%m%d_%H%M%S')}"
    try:
        api.create_job(api.JobIn(text=text, job_id=jid, style=style, aspect_ratio=aspect, mode=mode,
                                 target_s=target or None, speed=speed, language=None if language == "auto" else language))
    except Exception as e:  # validation (e.g. text too long) or a busy job
        raise gr.Error(str(getattr(e, "detail", e)))
    yield from follow(api.TASKS[jid])


def regenerate(job_id, scene_id, prompt, source, narration):
    if not (job_id and scene_id):
        raise gr.Error("Open or run a job first.")
    o = {k: v for k, v in (("prompt", prompt.strip()), ("narration", narration.strip())) if v}
    if source != "keep":
        o["source_type"] = source
    api.regenerate(job_id, scene_id, api.RegenerateIn(**o, visual=bool(set(o) - {"narration"}) or not narration.strip()))
    yield from follow(api.TASKS[job_id])


def open_job(job_id):
    return (f"**{job_id}** (opened from outputs/)", job_id, *view(job_id))


with gr.Blocks(title="Grids AI Cinematic Engine") as demo:
    gr.Markdown(f"# Grids AI Cinematic Engine\nText in {len(LANGS)} languages → storyboard → stock + local AI visuals → voice → "
                "synced subtitles → MP4. **AI and stock footage are labelled** in the corner of every scene.")
    job = gr.State()
    with gr.Row():
        with gr.Column(scale=3):
            text = gr.Textbox(label="Text", lines=8, rtl=True, max_length=api.MAX_TEXT)
            with gr.Row():
                language = gr.Dropdown([("auto-detect", "auto")] + [(v["name"], k) for k, v in LANGS.items()], value="auto",
                                       label="Language (narration + subtitles)")
                style = gr.Dropdown(STYLES, value=STYLES[0], label="Style", allow_custom_value=True)
                aspect = gr.Radio(["16:9", "9:16", "1:1"], value="16:9", label="Aspect ratio")
            with gr.Row():
                mode = gr.Dropdown(list(router.MODES), value="fast_demo", label="Mode",
                                   info="fast_demo ≈ 10 min (stock + SDXL); hybrid adds local Wan video clips (~10 min each)")
                target = gr.Slider(0, 120, value=0, step=5, label="Length (s, 0 = follow the narration)")
                speed = gr.Slider(0.7, 1.3, value=CFG.get("voice_speed", 1.0), step=0.05, label="Voice speed")
            go = gr.Button("Generate video", variant="primary")
            with gr.Row():
                existing = gr.Dropdown(jobs(), label="…or open an earlier job (pre-rendered samples)", scale=4)
                load = gr.Button("Open", scale=1)
        with gr.Column(scale=4):
            info = gr.Markdown("Idle.")
            video = gr.Video(label="Final video", interactive=False)
            files = gr.File(label="Downloads", file_count="multiple", interactive=False)
    table = gr.Dataframe(headers=["scene", "s", "narration", "source", "QA score", "QA", "why this source"],
                         label="Storyboard", wrap=True, interactive=False)
    gallery = gr.Gallery(label="Scenes (source badge in the caption)", columns=6, height="auto")
    with gr.Accordion("Regenerate one scene (the others are kept)", open=False):
        with gr.Row():
            scene = gr.Dropdown([], label="Scene")
            source = gr.Dropdown(SOURCES, value="keep", label="Source")
        prompt = gr.Textbox(label="New visual prompt (English, optional)", lines=2)
        narration = gr.Textbox(label="New narration (optional; re-voices this scene only)", lines=2, rtl=True)
        regen = gr.Button("Regenerate scene")

    outs = [info, job, video, files, table, gallery, scene]
    go.click(run_job, [text, language, style, aspect, mode, target, speed], outs)
    load.click(open_job, existing, outs)
    regen.click(regenerate, [job, scene, prompt, source, narration], outs)


if __name__ == "__main__":
    import uvicorn
    host, port = os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8000"))
    if host not in ("127.0.0.1", "localhost") and not api.API_KEY:
        raise SystemExit(f"HOST={host} exposes the engine to the network: set API_KEY first (docs/SERVER.md)")
    login = (lambda user, pw: secrets.compare_digest(pw.encode(), api.API_KEY.encode())) if api.API_KEY else None
    gr.mount_gradio_app(api.app, demo, path="/ui", allowed_paths=[str(ROOT / "outputs"), str(ROOT / "cache")], auth=login)
    print(f"UI  http://{host}:{port}/ui\nAPI http://{host}:{port}/docs")
    uvicorn.run(api.app, host=host, port=port)
