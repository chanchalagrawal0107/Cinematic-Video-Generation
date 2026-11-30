"""Phase 1 smoke tests: does each model run on this laptop, how long, how much VRAM.

Usage (project venv, ComfyUI running for the video/image tests):
    python bench/smoke.py sdxl wan21_t2v wan22_i2v tts
Appends one JSON line per test to bench/results.jsonl; outputs go to bench/out/.
"""
import json
import re
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from engine import generate  # noqa: E402

OUT = ROOT / "bench" / "out"
RESULTS = ROOT / "bench" / "results.jsonl"
PROMPT = "cinematic wide shot of a fisherman walking on a beach at sunrise, golden light, gentle waves, 35mm film look"
NEG = "blurry, distorted, low quality, watermark, text, deformed hands"
AR_TEXT = "مع بزوغ الفجر، خرج الصياد من منزله الصغير المطل على البحر، وحمل شباكه متجهاً نحو قاربه الخشبي."
EN_TEXT = "At sunrise, a young explorer walks through a dense forest surrounded by towering trees and morning mist."


class VramPeak:
    """Polls nvidia-smi once a second; .peak is the max MiB used on GPU 0 while active."""

    def __enter__(self):
        self.peak, self._stop = 0, threading.Event()
        threading.Thread(target=self._poll, daemon=True).start()
        return self

    def _poll(self):
        while not self._stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            self.peak = max(self.peak, int(out.split()[0]))
            time.sleep(1)

    def __exit__(self, *a):
        self._stop.set()


def record(test, model, params, fn):
    row = {"test": test, "model": model, "params": params, "ts": time.strftime("%Y-%m-%d %H:%M")}
    try:
        with VramPeak() as v:
            t0 = time.time()
            row["output"], extra = fn()
            row["seconds"] = round(time.time() - t0, 1)
        row.update(extra, ok=True, vram_peak_mib=v.peak)
    except Exception as e:  # a failed smoke test is a result, not a crash
        row.update(ok=False, error=f"{type(e).__name__}: {e}"[:1500])
    print(json.dumps(row, ensure_ascii=False))
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


# ---------- image / video (ComfyUI) ----------

def sdxl():
    p = dict(prompt=PROMPT, negative=NEG, width=1024, height=576, seed=42)
    def fn():
        paths, secs = generate.run("t2i_sdxl", OUT / "sdxl", prefix="smoke_sdxl", **p)
        return str(paths[0]), {"comfy_seconds": round(secs, 1)}
    record("t2i", "sdxl-base-1.0", p, fn)
    generate.free()


def _video(test, model, workflow, fps, p, **extra_values):
    def fn():
        frames, secs = generate.run(workflow, OUT / test, prefix=f"smoke_{test}", **p, **extra_values)
        mp4 = generate.frames_to_mp4(frames, OUT / f"{test}.mp4", fps)
        return str(mp4), {"comfy_seconds": round(secs, 1), "clip_seconds": round(len(frames) / fps, 2),
                          "sec_per_output_sec": round(secs / (len(frames) / fps), 1)}
    record(test, model, p, fn)
    generate.free()


def wan21_t2v(frames=33, steps=30):
    _video("wan21_t2v", "wan2.1-t2v-1.3B-fp16", "t2v_wan21", 16,
           dict(prompt=PROMPT, negative=NEG, width=832, height=480, frames=frames, steps=steps, seed=42))


def wan22_i2v(frames=33, steps=20, width=832, height=480):
    src = OUT / "sdxl" / "smoke_sdxl_00001_.png"
    _video("wan22_i2v", "wan2.2-ti2v-5B-Q4_K_M-gguf", "i2v_wan22", 24,
           dict(prompt="the fisherman walks slowly along the shore, waves roll in, camera slowly tracks", negative=NEG,
                width=width, height=height, frames=frames, steps=steps, seed=42, source=src.name),
           image=generate.upload_image(src))


def ltx_t2v(frames=49, steps=8):
    _video("ltx_t2v", "ltxv-2b-0.9.8-distilled-fp8", "t2v_ltx", 24,
           dict(prompt=PROMPT, negative=NEG, width=768, height=512, frames=frames, steps=steps, seed=42))


def ltx_i2v(frames=49, steps=8):
    src = OUT / "sdxl" / "smoke_sdxl_00001_.png"
    _video("ltx_i2v", "ltxv-2b-0.9.8-distilled-fp8", "i2v_ltx", 24,
           dict(prompt="the fisherman walks slowly along the shore, waves roll in, camera slowly tracks", negative=NEG,
                width=768, height=448, frames=frames, steps=steps, seed=42, source=src.name),
           image=generate.upload_image(src))


# ---------- speech ----------

def _norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))  # strip tashkeel
    s = s.translate(str.maketrans("أإآىة", "ااايه")).lower()
    return re.sub(r"[^\w\s]", " ", s).split()


def wer(ref, hyp):
    r, h = _norm(ref), _norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return round(d[-1] / max(len(r), 1), 3)


_whisper = None


def transcribe(wav, lang):
    global _whisper
    from faster_whisper import WhisperModel
    _whisper = _whisper or WhisperModel("medium", device="cuda", compute_type="int8_float16")
    segs, _ = _whisper.transcribe(str(wav), language=lang)
    return " ".join(s.text for s in segs).strip()


def tts():
    tts_chatterbox()
    tts_piper()


def tts_chatterbox():
    import torchaudio as ta
    OUT.mkdir(parents=True, exist_ok=True)

    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    holder = {}

    def load():
        holder["m"] = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
        return "loaded", {}
    record("tts_load", "chatterbox-multilingual", {}, load)

    for lang, text in (("ar", AR_TEXT), ("en", EN_TEXT)):
        def fn(lang=lang, text=text):
            m = holder["m"]
            wav = m.generate(text, language_id=lang)
            path = OUT / f"tts_chatterbox_{lang}.wav"
            ta.save(str(path), wav, m.sr)
            return str(path), {"audio_seconds": round(wav.shape[-1] / m.sr, 2)}
        row = record(f"tts_{lang}", "chatterbox-multilingual", {"language_id": lang}, fn)
        if row["ok"]:
            hyp = transcribe(row["output"], lang)
            _append_qa(row, text, hyp)
    holder.clear()
    import torch
    torch.cuda.empty_cache()


def tts_piper():
    import wave
    from piper import PiperVoice
    for lang, voice, text in (("ar", "ar_JO-kareem-medium", AR_TEXT), ("en", "en_US-lessac-medium", EN_TEXT)):
        def fn(voice=voice, text=text, lang=lang):
            vdir = ROOT / "models" / "piper"
            if not (vdir / f"{voice}.onnx").exists():
                subprocess.run([sys.executable, "-m", "piper.download_voices", "--download-dir", str(vdir), voice], check=True)
            v = PiperVoice.load(str(vdir / f"{voice}.onnx"))
            path = OUT / f"tts_piper_{lang}.wav"
            with wave.open(str(path), "wb") as wf:
                v.synthesize_wav(text, wf)
            with wave.open(str(path)) as wf:
                dur = wf.getnframes() / wf.getframerate()
            return str(path), {"audio_seconds": round(dur, 2)}
        row = record(f"tts_{lang}", f"piper-{voice}", {}, fn)
        if row["ok"]:
            _append_qa(row, text, transcribe(row["output"], lang))


def _append_qa(row, ref, hyp):
    qa = {"test": row["test"] + "_whisper_qa", "model": row["model"], "whisper": "faster-whisper-medium",
          "transcript": hyp, "wer": wer(ref, hyp), "ts": row["ts"]}
    print(json.dumps(qa, ensure_ascii=False))
    with RESULTS.open("a", encoding="utf-8") as f:
        f.write(json.dumps(qa, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    assert wer("مع بزوغ الفجر", "مع بزوغ الفجر") == 0.0 and wer("a b c d", "a x c") == 0.5  # self-check
    for name in sys.argv[1:]:
        globals()[name]()
