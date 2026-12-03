"""Phase 8 render queue (README Phase 8 step 1): every sample video, then the benchmark. One GPU job at a time.

Samples resume from outputs/<job>/storyboard.json (routes and clips rendered in Phases 3-4 are kept).
Sample 05 (long text): the full storyboard is voiced end to end (full narration + measured vs estimated length), and a
representative 30-45 s segment (its first scenes) is rendered as job 05_honeybees_ar_segment.

Usage (ComfyUI + Ollama running, API server stopped): python bench/phase8_run.py [samples] [segment] [bench]
"""
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import pipeline, subtitles, voice  # noqa: E402
from engine.schema import Storyboard  # noqa: E402

SAMPLES = ["02_souk_ar", "03_water_cycle_ar", "04_explorer_en", "06_character_en"]
SEGMENT_S = (30, 45)


def step(name, fn):
    t0 = time.time()
    print(f"\n=== {name} ===", flush=True)
    try:
        out = fn()
        print(f"=== {name}: done in {time.time() - t0:.0f} s → {out}", flush=True)
    except Exception:
        traceback.print_exc()
        print(f"=== {name}: FAILED after {time.time() - t0:.0f} s", flush=True)


def sample(job):
    return pipeline.run((ROOT / "samples" / "inputs" / f"{job}.txt").read_text(encoding="utf-8"), job)


def long_text(job="05_honeybees_ar"):
    """Full narration of the long text (no visuals): measured length vs the storyboard's estimate."""
    d = pipeline.job_dir(job)
    d.mkdir(parents=True, exist_ok=True)
    f = d / "storyboard.json"
    sb = Storyboard.model_validate_json((f if f.exists() else ROOT / "samples" / "storyboards" / f"{job}.json").read_text(encoding="utf-8"))
    estimate = sb.timings_s.get("estimate_s") or sb.estimated_duration_s
    sb.timings_s["estimate_s"] = estimate
    pipeline.timed(sb, "voice", voice.voice, sb, d)
    pipeline.timed(sb, "voice_qa", voice.qa, sb, d / "narration.wav")
    voice.free_whisper()
    subtitles.write_all(sb, d)
    pipeline.save(sb)
    return f"{len(sb.scenes)} scenes, estimate {estimate} s → measured {sb.estimated_duration_s} s, WER {sb.narration_wer}"


def segment(job="05_honeybees_ar"):
    """First scenes of the voiced long text up to 30-45 s → its own job, rendered like any sample."""
    full = pipeline.load(job)
    k, t = 0, 0.0
    while k < len(full.scenes) and t < SEGMENT_S[0]:
        t += full.scenes[k].duration_s
        k += 1
    seg_id = f"{job}_segment"
    if not (pipeline.job_dir(seg_id) / "storyboard.json").exists():
        scenes = [s.model_copy(update={"audio_path": None, "source_type": None}) for s in full.scenes[:k]]
        seg = full.model_copy(update={"job_id": seg_id, "scenes": scenes, "source_text": " ".join(s.narration for s in scenes),
                                      "estimated_duration_s": round(t, 1), "narration_wer": None, "timings_s": {}})
        pipeline.job_dir(seg_id).mkdir(parents=True, exist_ok=True)
        pipeline.save(seg)
        print(f"segment: scenes 1-{k} of {len(full.scenes)}, ~{t:.1f} s (target {SEGMENT_S})")
    return pipeline.run("", seg_id)


if __name__ == "__main__":
    what = sys.argv[1:] or ["samples", "segment", "bench"]
    if "samples" in what:
        for job in SAMPLES:
            step(job, lambda job=job: sample(job))
    if "segment" in what:
        step("05 full narration", long_text)
        step("05 segment", segment)
    if "bench" in what:
        sys.path.insert(0, str(ROOT / "bench"))
        import phase8_bench
        for pid in phase8_bench.PROMPTS:
            step(f"benchmark {pid}", lambda pid=pid: phase8_bench.bench(pid))
    print("\nALL DONE", flush=True)
