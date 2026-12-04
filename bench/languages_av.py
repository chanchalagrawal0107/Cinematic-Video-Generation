"""Per-language voice + subtitle check (no LLM, no visuals): the test sentence of every config.yaml language becomes a
2-scene storyboard → voice → Whisper QA → subtitles → one frame per cue with the subtitles + disclaimer card burned in.

Run: python bench/languages_av.py [lang ...] → outputs/lang_<code>/ (narration.wav, subs.*, frames.jpg) + a table:
measured WER (characters for Chinese/Japanese) and narration words/s (config.yaml `wps`).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bench.test_languages import TEXTS  # noqa: E402
from engine import compose, subtitles, voice  # noqa: E402
from engine.analyze import LANGS, ROOT, join, split_clauses, words  # noqa: E402
from engine.schema import Storyboard  # noqa: E402

base = Storyboard.model_validate_json((ROOT / "samples" / "storyboards" / "01_fisherman_ar.json").read_text(encoding="utf-8"))
rows = []
for lang in sys.argv[1:] or list(LANGS):
    clauses = split_clauses(TEXTS[lang])
    half = len(clauses) // 2
    texts = [join(clauses[:half], lang), join(clauses[half:], lang)]
    scenes = [s.model_copy(update={"id": f"S0{i + 1}", "source_text": t, "narration": t, "subtitle": t, "audio_path": None})
              for i, (s, t) in enumerate(zip(base.scenes, texts))]
    sb = base.model_copy(update={"job_id": f"lang_{lang}", "language": lang, "scenes": scenes, "target_s": None})
    d = ROOT / "outputs" / sb.job_id
    d.mkdir(parents=True, exist_ok=True)
    track = voice.voice(sb, d, min_scene_s=0)
    voice.qa(sb, track)
    subtitles.write_all(sb, d)
    speech = sum(voice.wav_seconds(ROOT / s.audio_path) for s in sb.scenes)
    cues = subtitles.cues(sb, subtitles.load_words(d))
    total = sum(s.duration_s for s in sb.scenes)
    (d / "check.ass").write_text(subtitles.ass(cues, sb, [(0, total, "Stock · Pexels — Ana Müller")],
                                              (0, total, LANGS[lang]["disclaimer"])), encoding="utf-8")
    fonts = os.path.relpath(ROOT / "assets" / "fonts", d).replace("\\", "/")
    times = "+".join(f"eq(n\\,{round((a + b) / 2 * 24)})" for a, b, _ in cues)
    compose.ffmpeg("-f", "lavfi", "-i", f"color=c=0x40506a:s=1280x720:r=24:d={total:.2f}", "-vf",
                   f"ass=check.ass:fontsdir={fonts},select='{times}',scale=640:-1,tile=1x{len(cues)}", "-frames:v", 1,
                   "frames.jpg", cwd=d)
    rows.append((lang, LANGS[lang]["voice"], sb.narration_wer, round(sum(map(words, texts)) / speech, 2), len(cues)))
    print(*rows[-1], flush=True)

print("\n| lang | voice | WER | words/s | cues |\n|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(map(str, r)) + " |")
