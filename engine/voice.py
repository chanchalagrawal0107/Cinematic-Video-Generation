"""Phase 5: narration per scene (Piper, CPU; Chatterbox Multilingual where config.yaml says so) + Whisper WER QA.

Piper won the Phase 1 WER test (AR 0.059 vs Chatterbox 0.12-0.41), runs on CPU and leaves the GPU to the visuals.
Its Arabic voice adds tashkeel itself (libtashkeel); `tashkeel=False` turns that off for the with/without comparison.
Chatterbox (MIT) voices Chinese, Japanese and Korean: Piper's voices there are non-commercial or unlicensed (README §12).

Timeline contract (Phase 6 composes to it): scene k starts at the sum of the earlier scenes' duration_s, and its
narration starts LEAD_S into the scene. Narrated scenes last max(audio + PAD_S, min_scene_s); min_scene_s defaults to
the storyboard's target_s shared across the narrated scenes (never under MIN_SCENE_S).

CLI: python -m engine.voice outputs/01_fisherman_ar/storyboard.json [--speed 1.0] [--min-scene 5]
     → outputs/<job>/audio/S01.wav…, narration.wav, subs.srt/.vtt/.ass; durations + narration_wer in storyboard.json
"""
import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
import wave
from functools import lru_cache
from pathlib import Path

from engine.analyze import CFG, CJK, LANGS, MIN_SCENE_S, ROOT, words
from engine.schema import Storyboard

VOICE_DIR = ROOT / "models" / "piper"
LEAD_S, PAD_S = 0.2, 0.4  # narration starts 0.2 s into its scene; 0.2 s of air after it


def normalize(text, lang):
    """Pronunciation map (config.yaml) first, then digits → words ('3' → 'ثلاثة'); Arabic-Indic digits included."""
    from num2words import CONVERTER_CLASSES, num2words
    for k, v in (CFG.get("pronunciation") or {}).get(lang, {}).items():
        text = text.replace(k, v)
    if lang not in CONVERTER_CLASSES:  # Chinese, Urdu: the TTS front end reads digits itself
        return text
    # ponytail: integers only; "2.5" is read as two numbers. No sample has decimals.
    return re.sub(r"\d+", lambda m: num2words(int(m.group()), lang=lang), text)


@lru_cache(maxsize=None)
def load_voice(lang):
    from piper import PiperVoice
    name = LANGS[lang]["voice"]
    if not (VOICE_DIR / f"{name}.onnx").exists():
        subprocess.run([sys.executable, "-m", "piper.download_voices", "--download-dir", str(VOICE_DIR), name], check=True)
    return PiperVoice.load(str(VOICE_DIR / f"{name}.onnx"))


def wav_seconds(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


@lru_cache(maxsize=None)
def chatterbox():
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    return ChatterboxMultilingualTTS.from_pretrained(device="cuda")


def free_tts():
    if chatterbox.cache_info().currsize:
        import torch
        chatterbox.cache_clear()
        torch.cuda.empty_cache()


def synth(text, lang, out, speed=1.0, tashkeel=True):
    out.parent.mkdir(parents=True, exist_ok=True)
    if LANGS[lang]["voice"] == "chatterbox":
        import torch
        import torchaudio
        m = chatterbox()
        # Sampled decoding can run on past the text (measured: 27 s of babble after a 4 s Chinese line at the default
        # temperature 0.8). Temperature 0.5, and a take over 2.5x the expected length is redone with the next seed.
        for seed in range(3):
            torch.manual_seed(seed)  # same text → same take
            wav = m.generate(normalize(text, lang), language_id=lang, temperature=0.5)
            if wav.shape[-1] / m.sr <= 2 + 2.5 * words(text) / LANGS[lang]["wps"]:
                break
        torchaudio.save(str(out), wav, m.sr, encoding="PCM_S", bits_per_sample=16)
        if speed != 1.0:  # no speed parameter
            tmp = out.with_suffix(".tmp.wav")
            out.replace(tmp)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp, "-filter:a", f"atempo={speed}", out], check=True)
            tmp.unlink()
        return wav_seconds(out)
    from piper import SynthesisConfig
    v = load_voice(lang)
    v.use_tashkeel = tashkeel
    with wave.open(str(out), "wb") as w:
        v.synthesize_wav(normalize(text, lang), w, syn_config=SynthesisConfig(length_scale=1 / speed))
    return wav_seconds(out)


def starts(sb):
    """Start time of every scene on the final timeline."""
    t, out = 0.0, []
    for s in sb.scenes:
        out.append(t)
        t += s.duration_s
    return out


def voice(sb, job_dir, speed=None, min_scene_s=None, tashkeel=True, redo=None):
    """TTS every narrated scene (redo: only these scene ids; the rest keep their audio), fit scene durations to the
    real audio, write the narration track."""
    speed = speed or CFG.get("voice_speed", 1.0)
    if min_scene_s is None:  # same rule as the storyboard (analyze.py): the target minus silent shots, per narrated scene
        silent, narrated = sum(s.duration_s for s in sb.scenes if not s.narration), sum(bool(s.narration) for s in sb.scenes)
        min_scene_s = max(MIN_SCENE_S, ((sb.target_s or 0) - silent) / max(narrated, 1))
    for s in sb.scenes:
        if not s.narration:
            s.audio_path = None
            continue
        if redo is not None and s.id not in redo and s.audio_path and Path(s.audio_path).exists():
            continue
        wav = job_dir / "audio" / f"{s.id}.wav"
        secs = synth(s.narration, sb.language, wav, speed, tashkeel)
        s.audio_path = str(wav.resolve())
        s.duration_s = round(max(secs + PAD_S, min_scene_s), 2)
    free_tts()
    sb.estimated_duration_s = round(sum(s.duration_s for s in sb.scenes), 1)
    return narration_track(sb, job_dir / "narration.wav")


def narration_track(sb, out):
    """All scene clips on one track at their timeline offsets (silence between); same rate as Piper's output."""
    clips = [(t + LEAD_S, ROOT / s.audio_path) for t, s in zip(starts(sb), sb.scenes) if s.audio_path]
    with wave.open(str(clips[0][1])) as w:
        params = w.getparams()
    rate, width = params.framerate, params.sampwidth * params.nchannels
    with wave.open(str(out), "wb") as dst:
        dst.setparams(params)
        pos = 0
        for t, p in clips:
            gap = max(0, int(t * rate) - pos)
            dst.writeframes(b"\0" * gap * width)
            with wave.open(str(p)) as w:
                frames = w.readframes(w.getnframes())
            dst.writeframes(frames)
            pos += gap + len(frames) // width
        dst.writeframes(b"\0" * max(0, int(sum(s.duration_s for s in sb.scenes) * rate) - pos) * width)
    return out


# ---------- QA: Whisper transcript vs the source text ----------

def _norm(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))  # strip tashkeel
    s = s.translate(str.maketrans("أإآىة", "ااايه")).lower()
    # Chinese, Japanese, Korean: one token per character (CER). Korean spacing varies ("밀어 넣었다" = "밀어넣었다").
    per_char = CJK + "ᄀ-ᇿ가-힯"  # + Hangul jamo (NFKD splits syllables into them) and syllables
    # Punctuation and symbols by Unicode category, not [^\w]: Devanagari vowel signs (ि ं) aren't \w and would split words.
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return re.findall(rf"[{per_char}]|[^\s{per_char}]+", s)


def wer(ref, hyp):
    r, h = _norm(ref), _norm(hyp)
    d = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(h, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return round(d[-1] / max(len(r), 1), 3)


_whisper = None


def transcribe(wav, lang, word_times=False):
    """Whisper transcript; word_times=True also returns [(word, start_s, end_s)] (subtitle timing, Phase 6)."""
    global _whisper
    import torch  # noqa: F401  puts torch/lib (cuBLAS, cuDNN) on the DLL path; CTranslate2 can't find them otherwise
    from faster_whisper import WhisperModel
    _whisper = _whisper or WhisperModel("medium", device="cuda", compute_type="int8_float16")
    hint = "以下是普通话的句子。" if lang == "zh" else None  # else Whisper may write Traditional characters (scored as errors)
    segs = list(_whisper.transcribe(str(wav), language=lang, word_timestamps=word_times, initial_prompt=hint)[0])
    text = " ".join(s.text for s in segs).strip()
    return (text, [(w.word.strip(), round(w.start, 3), round(w.end, 3)) for s in segs for w in s.words]) if word_times else text


def free_whisper():
    global _whisper
    _whisper = None


def qa(sb, narration_wav):
    """WER of the narration track; the same pass saves Whisper's word times to words.json for subtitle timing."""
    hyp, words = transcribe(narration_wav, sb.language, word_times=True)
    sb.narration_wer = wer(" ".join(s.narration for s in sb.scenes), hyp)
    Path(narration_wav).with_name("words.json").write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")
    return hyp


if __name__ == "__main__":
    assert wer("مع بزوغ الفجر", "مَعَ بُزوغِ الفَجْر") == 0.0 and wer("a b c d", "a x c") == 0.5  # self-check
    assert normalize("عام 3", "ar") == "عام ثلاثة" and normalize("3 trees", "en") == "three trees" and normalize("3条", "zh") == "3条"
    assert wer("老渔夫", "老漁夫") == 0.333 and wer("밀어 넣었다", "밀어넣었다") == 0.0
    from engine import subtitles
    ap = argparse.ArgumentParser()
    ap.add_argument("storyboards", nargs="+", help="outputs/<job>/storyboard.json")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--min-scene", type=float, help="floor for narrated scenes (s); default from the storyboard's target_s")
    ap.add_argument("--no-tashkeel", action="store_true")
    a = ap.parse_args()
    for f in map(Path, a.storyboards):
        sb = Storyboard.model_validate_json(f.read_text(encoding="utf-8"))
        job = f.parent
        t0 = time.time()
        track = voice(sb, job, a.speed, a.min_scene, not a.no_tashkeel)
        sb.timings_s["voice"] = round(time.time() - t0, 1)
        t0 = time.time()
        hyp = qa(sb, track)
        sb.timings_s["voice_qa"] = round(time.time() - t0, 1)
        subs = subtitles.write_all(sb, job)
        f.write_text(sb.model_dump_json(indent=2), encoding="utf-8")
        print(f"{sb.job_id}: {sb.estimated_duration_s} s, WER {sb.narration_wer}, voice {sb.timings_s['voice']} s, "
              f"QA {sb.timings_s['voice_qa']} s → {', '.join(p.name for p in subs)}\n  whisper: {hyp}")
