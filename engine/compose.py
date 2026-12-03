"""Phase 6: FFmpeg composition (README §6 Phase 6). One normalisation pass per scene, then one final pass.

Per scene → norm_<aspect>/S01.mp4: scale/crop to 1280×720 · 720×1280 · 720×720, 24 fps, yuv420p. A video shorter than
its scene is slowed (≤1.5×), then ping-pong looped; an image gets a Ken Burns move that follows camera_movement.
Final pass: xfade between scenes, burned ASS (subtitles + corner source labels), narration + music ducked under it
(sidechaincompress), loudnorm −16 LUFS, soft SRT track → final_16x9.mp4.

Timeline contract (Phase 5): scene k starts at the sum of the earlier duration_s, and so does its narration and its
subtitles. Every clip but the last is padded by its transition length, so xfade offset k = start of scene k exactly
and the video lasts sum(duration_s), the length of narration.wav.

CLI: python -m engine.compose outputs/01_fisherman_ar/storyboard.json [--aspect 16:9 9:16 1:1]
"""
import math
import os
import subprocess
import time
from pathlib import Path

from engine import subtitles, voice
from engine.voice import CFG, ROOT

FPS = 24
SIZE = subtitles.PLAY_RES
VIDEO = ("stock_video", "ai_video", "ai_image_i2v")
XFADE = {"fade": "fade", "dissolve": "dissolve", "wipe": "wipeleft", "fade to black": "fadeblack"}  # "cut" → 1 frame
MAX_STRETCH = 1.5
ZOOM = 0.15  # Ken Burns: 15% zoom or pan travel over the scene
PROVIDERS = {"commons": "Wikimedia Commons", "openverse": "Openverse", "pexels": "Pexels", "pixabay": "Pixabay"}
AI_MODEL = {"ai_video": "Wan2.1", "ai_image_i2v": "Wan2.2", "ai_image_kenburns": "SDXL"}


def ffmpeg(*args, cwd=None):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *map(str, args)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"ffmpeg failed: {r.stderr[-2000:]}")


def seconds(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
                                capture_output=True, text=True, check=True).stdout)


def overlap(s, last):
    """How long scene s overlaps the next one (its clip is padded by this)."""
    return 0.0 if last else CFG["transition_s"] if s.transition in XFADE else 1 / FPS


def label(s):
    """On-screen source tag (README rule 6): AI and stock footage are always distinguishable."""
    if s.source_type.startswith("stock"):
        name = PROVIDERS.get(s.provider.split(":")[0], s.provider.split(":")[0])
        return f"Stock · {name}" + (f" — {s.author[:40]}" if s.author else "")
    return f"AI-generated · {AI_MODEL[s.source_type]}"


def ken_burns(move, n, w, h):
    """zoompan expressions for camera_movement over n frames (pans and tilts travel across a 15% zoomed frame)."""
    t, cx, cy = f"on/{n}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    px, py = f"(iw-iw/zoom)*{t}", f"(ih-ih/zoom)*{t}"
    z, x, y = {
        "slow dolly out": (f"{1 + ZOOM}-{ZOOM}*{t}", cx, cy),
        "pan right": (1 + ZOOM, px, cy), "tracking": (1 + ZOOM, px, cy),
        "pan left": (1 + ZOOM, f"(iw-iw/zoom)*(1-{t})", cy),
        "tilt down": (1 + ZOOM, cx, py),
        "tilt up": (1 + ZOOM, cx, f"(ih-ih/zoom)*(1-{t})"), "crane up": (1 + ZOOM, cx, f"(ih-ih/zoom)*(1-{t})"),
    }.get(move, (f"1+{ZOOM}*{t}", cx, cy))  # dolly/zoom in, static and the rest: a slow push in
    return f"zoompan=z='{z}':x='{x}':y='{y}':d={n}:s={w}x{h}:fps={FPS}"


def normalize(s, out, secs, w, h):
    """One scene's visual → a clip at least secs long (whole frames, rounded up) at the target size."""
    n = math.ceil(secs * FPS)
    fit = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
    if s.source_type in VIDEO:
        src = seconds(s.asset_path)
        stretch = min(MAX_STRETCH, secs / src) if secs > src else 1.0
        g = f"[0:v]setpts={stretch:.4f}*PTS,fps={FPS},{fit}"
        if src * stretch < secs:  # still short: forward + backward, looped
            g += ",split[a][b];[b]reverse[r];[a][r]concat=n=2:v=1:a=0,loop=loop=-1:size=32767"
        inp = ["-t", f"{secs / stretch + 0.5:.2f}", "-i", s.asset_path]  # don't decode minutes of a long stock clip
    else:  # Ken Burns on a 3× frame: zoompan rounds x/y to whole pixels, which jitters at the output size
        g = f"[0:v]scale={w * 3}:{h * 3}:force_original_aspect_ratio=increase,crop={w * 3}:{h * 3},{ken_burns(s.camera_movement, n, w, h)}"
        inp = ["-i", s.asset_path]
    ffmpeg(*inp, "-filter_complex", g + ",format=yuv420p[v]", "-map", "[v]", "-frames:v", n, "-r", FPS,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", 16, out)
    return out


def compose(sb, job_dir, aspect=None):
    """Storyboard with assets + narration → final_<aspect>.mp4 in job_dir. Returns its path."""
    job_dir = Path(job_dir).resolve()
    if aspect and aspect != sb.aspect_ratio:
        sb = sb.model_copy(update={"aspect_ratio": aspect})  # 9:16 / 1:1 exports: same scenes, re-cropped, re-wrapped subs
    tag, (w, h) = sb.aspect_ratio.replace(":", "x"), SIZE[sb.aspect_ratio]
    missing = [s.id for s in sb.scenes if not (s.asset_path and Path(s.asset_path).exists())]
    if missing:
        raise FileNotFoundError(f"{sb.job_id}: no visual for {missing}; render them first (engine.pipeline)")
    narration = job_dir / "narration.wav"
    total = sum(s.duration_s for s in sb.scenes)
    starts = voice.starts(sb)

    norm = job_dir / f"norm_{tag}"
    norm.mkdir(exist_ok=True)
    # +2 spare frames: a clip rounded down to whole frames ends before its xfade does, and ffmpeg then silently ends
    # the whole video there (measured: a 10 s picture under 35 s of audio). Frames after a transition are dropped.
    clips = [normalize(s, norm / f"{s.id}.mp4", s.duration_s + overlap(s, i == len(sb.scenes) - 1) + 2 / FPS, w, h)
             for i, s in enumerate(sb.scenes)]

    labels = [(t, t + s.duration_s, label(s)) for t, s in zip(starts, sb.scenes)]
    burn = job_dir / f"burn_{tag}.ass"
    card = (0.0, min(4.5, total), CFG["disclaimer"][sb.language]) if sb.analysis.content_type == "historical" else None
    burn.write_text(subtitles.ass(subtitles.cues(sb, subtitles.load_words(job_dir)), sb, labels, card), encoding="utf-8")

    v, g = "0:v", []
    for i, s in enumerate(sb.scenes[:-1], 1):
        d = overlap(s, False)
        g.append(f"[{v}][{i}:v]xfade=transition={XFADE.get(s.transition, 'fade')}:duration={d:.4f}:offset={starts[i]:.4f}[x{i}]")
        v = f"x{i}"
    # filter args choke on 'C:' and backslashes: run in the job dir with relative forward-slash paths
    fonts = os.path.relpath(ROOT / "assets" / "fonts", job_dir).replace("\\", "/")
    g.append(f"[{v}]ass={burn.name}:fontsdir={fonts}[vout]")

    n, inputs = len(clips), [a for c in clips for a in ("-i", c)] + ["-i", narration]
    stereo = "aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo"
    music = CFG.get("music") and ROOT / CFG["music"]
    if music:
        inputs += ["-stream_loop", -1, "-i", music]
        g += [f"[{n}:a]{stereo},asplit=2[nar][key]",
              f"[{n + 1}:a]atrim=duration={total:.3f},{stereo},volume={CFG['music_volume']},"
              f"afade=t=in:d=1.5,afade=t=out:st={max(total - 2.5, 0):.3f}:d=2.5[bed]",
              "[bed][key]sidechaincompress=threshold=0.02:ratio=10:attack=20:release=600[duck]",  # music dips under speech
              "[duck][nar]amix=inputs=2:normalize=0:duration=first[mix]"]
    else:
        g.append(f"[{n}:a]{stereo}[mix]")
    g.append("[mix]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[aout]")
    inputs += ["-i", job_dir / "subs.srt"]

    out = job_dir / f"final_{tag}.mp4"
    ffmpeg(*inputs, "-filter_complex", ";".join(g), "-map", "[vout]", "-map", "[aout]", "-map", f"{n + 1 + bool(music)}:s",
           "-c:v", "libx264", "-preset", "medium", "-crf", 20, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-c:s", "mov_text", "-metadata:s:s:0", f"language={'ara' if sb.language == 'ar' else 'eng'}",
           "-t", f"{total:.3f}", "-movflags", "+faststart", out.name, cwd=job_dir)
    pic = video_seconds(out)
    if pic < total - 0.1:
        raise RuntimeError(f"{out.name}: the picture ends at {pic:.2f} s but the timeline is {total:.2f} s")
    return out


def video_seconds(path):
    """Length of the video stream alone (the container length includes the audio)."""
    return float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
                                 "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout)


if __name__ == "__main__":
    import argparse
    from engine.schema import Storyboard
    assert ken_burns("pan left", 120, 1280, 720).startswith("zoompan=z='1.15':x='(iw-iw/zoom)*(1-on/120)'")  # self-check
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboards", nargs="+")
    ap.add_argument("--aspect", nargs="+", choices=list(SIZE))
    a = ap.parse_args()
    for f in map(Path, a.storyboards):
        sb = Storyboard.model_validate_json(f.read_text(encoding="utf-8"))
        for asp in a.aspect or [sb.aspect_ratio]:
            t0 = time.time()
            out = compose(sb, f.parent, asp)
            print(f"{out}: picture {video_seconds(out):.2f} s (timeline {sum(s.duration_s for s in sb.scenes):.2f} s), "
                  f"composed in {time.time() - t0:.0f} s")
