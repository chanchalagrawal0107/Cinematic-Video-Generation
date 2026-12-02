"""Phase 5 evidence: Arabic TTS with/without diacritics (Whisper WER) + a burned-subtitle frame.

Usage (project venv; run `python -m engine.voice outputs/01_fisherman_ar/storyboard.json` first):
    python bench/phase5.py tashkeel burn
"""
import json
import subprocess
import sys
import time

sys.path.insert(0, "bench")
from smoke import OUT, RESULTS, ROOT  # noqa: E402
from engine import voice  # noqa: E402

# Sample 01 hand-diacritized (full tashkeel), to compare against Piper's own libtashkeel and against none.
AR_01_HAND = ("مَعَ بُزُوغِ الفَجْرِ، خَرَجَ الصَّيَّادُ مِنْ مَنْزِلِهِ الصَّغِيرِ المُطِلِّ عَلَى البَحْرِ، وَحَمَلَ شِبَاكَهُ "
              "مُتَّجِهًا نَحْوَ قَارِبِهِ الخَشَبِيِّ، بَيْنَمَا بَدَأَتْ أَشِعَّةُ الشَّمْسِ الذَّهَبِيَّةُ تَنْعَكِسُ عَلَى سَطْحِ "
              "المِيَاهِ. صَعِدَ الصَّيَّادُ إِلَى قَارِبِهِ وَأَبْحَرَ بِهُدُوءٍ نَحْوَ الأُفُقِ، حَيْثُ كَانَتْ أَسْرَابُ الطُّيُورِ "
              "تُحَلِّقُ فَوْقَ البَحْرِ فِي مَشْهَدٍ يَجْمَعُ بَيْنَ جَمَالِ الطَّبِيعَةِ وَهُدُوءِ الصَّبَاحِ.")


def tashkeel(runs=2):
    """Piper samples noise, so each variant is synthesized `runs` times. WER ignores diacritics on both sides."""
    cases = [(f, src, mode) for f in ("01_fisherman_ar", "02_souk_ar", "03_water_cycle_ar")
             for src, mode in (("plain", "piper_tashkeel"), ("plain", "none"))]
    cases += [("01_fisherman_ar", "hand", "none"), ("01_fisherman_ar", "hand", "piper_tashkeel")]
    for f, src, mode in cases:
        text = AR_01_HAND if src == "hand" else (ROOT / "samples" / "inputs" / f"{f}.txt").read_text(encoding="utf-8").strip()
        for run in range(runs):
            wav = OUT / "tts_tashkeel" / f"{f}_{src}_{mode}_{run}.wav"
            t0 = time.time()
            secs = voice.synth(text, "ar", wav, tashkeel=mode == "piper_tashkeel")
            hyp = voice.transcribe(wav, "ar")
            row = {"test": "tts_ar_tashkeel", "model": "piper-ar_JO-kareem-medium", "sample": f, "input": src,
                   "tashkeel": mode, "run": run, "audio_seconds": round(secs, 2), "synth_seconds": round(time.time() - t0, 1),
                   "wer": voice.wer(text, hyp), "transcript": hyp, "ts": time.strftime("%Y-%m-%d %H:%M")}
            print(json.dumps({k: row[k] for k in ("sample", "input", "tashkeel", "run", "wer")}))
            with RESULTS.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def burn(job="01_fisherman_ar", bg="keyframe_S05.png", at=24.0):
    """One frame with subs.ass burned in at `at` seconds → docs/img; proves libass shapes and orders the Arabic."""
    out = ROOT / "docs" / "img" / f"subs_{job}_burned.jpg"
    vf = (f"scale=1280:720,setpts=PTS+{at}/TB,"
          f"ass=outputs/{job}/subs.ass:fontsdir=assets/fonts")  # relative paths: ffmpeg filter args choke on 'C:'
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f"outputs/{job}/{bg}", "-vf", vf, "-frames:v", "1", str(out)],
                   cwd=ROOT, check=True)
    print(out)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
