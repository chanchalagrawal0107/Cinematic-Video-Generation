"""Phase 1 follow-up: can Chatterbox Arabic intelligibility be fixed by settings? (Whisper WER, 2 seeds each)"""
import json, sys, torch, torchaudio as ta
sys.path.insert(0, "bench")
from smoke import AR_TEXT, OUT, RESULTS, transcribe, wer
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

m = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
variants = {"default": {}, "cfg0": {"cfg_weight": 0.0}, "cfg0_exag0.3": {"cfg_weight": 0.0, "exaggeration": 0.3},
            "cfg0.3_temp0.5": {"cfg_weight": 0.3, "temperature": 0.5}}
for name, kw in variants.items():
    for seed in (1, 2):
        torch.manual_seed(seed)
        wav = m.generate(AR_TEXT, language_id="ar", **kw)
        p = OUT / f"tts_cb_ar_{name}_s{seed}.wav"
        ta.save(str(p), wav, m.sr)
        hyp = transcribe(p, "ar")
        row = {"test": "tts_ar_variant", "model": "chatterbox-multilingual", "variant": name, "kwargs": kw, "seed": seed,
               "audio_seconds": round(wav.shape[-1] / m.sr, 2), "wer": wer(AR_TEXT, hyp), "transcript": hyp}
        print(json.dumps(row, ensure_ascii=False))
        RESULTS.open("a", encoding="utf-8").write(json.dumps(row, ensure_ascii=False) + "\n")
