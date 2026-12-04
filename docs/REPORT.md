# Deliverable 01 — Technical Research Document

**Grids AI Cinematic Engine:** Arabic (and multilingual) text → storyboard → stock + locally generated visuals → narration → synced subtitles → composed MP4.
**Date:** 2026-12-04 · **Test machine:** Acer Nitro V, i5-13th gen, RTX 3050 Laptop **6 GB VRAM**, 16 GB RAM, Windows 11.
**Tags:** `[M]` measured on the test machine · `[P]` projected, or taken from documentation.
**Companion documents:** [MODEL_COMPARISON.md](MODEL_COMPARISON.md) (Deliverable 02) · [COST_INFRA.md](COST_INFRA.md) (Deliverable 06) · [PRESENTATION.md](PRESENTATION.md) (Deliverable 07) · [SERVER.md](SERVER.md) (deployment) · [README](../README.md) (plan, decisions log §12, results §11).

---

## 1. Executive summary

We built a working, fully self-hosted text-to-video engine on a 6 GB laptop GPU. It takes an Arabic paragraph and returns a 720p MP4 with Arabic narration, connected right-to-left subtitles timed to the spoken words, ducked music, and a mix of stock footage and locally generated AI video. Every shot is labelled as AI or stock.

- **No commercial AI API in the pipeline.** The LLM (Qwen3-8B), image model (SDXL), video models (Wan 2.1 T2V-1.3B, Wan 2.2 TI2V-5B), voices (Piper, Chatterbox), speech recognition (faster-whisper) and image–text scorer (SigLIP) all run on the local GPU or CPU. Every default model is Apache-2.0, MIT or OpenRAIL++.
- **Arabic meaning is preserved by construction.** The LLM never rewrites the narration. Code splits the text into clauses, the LLM groups clause ids into scenes, and a validator enforces every clause, once, in order. Analysis recall against the PDF's expected elements: **0.979** over six samples `[M]`.
- **Six sample videos plus standalone T2V and I2V clips** were produced (README §11), including a three-scene character-consistency test.
- **The scene router** sends each scene to the cheapest source that can show it: stock (SigLIP-reranked), AI image with a camera move, image-to-video for recurring characters, or text-to-video. Hybrid mode costs **about $0.17 per finished minute** on a rented RTX 4090 `[P]`, against $1.20–6.00 for commercial video APIs `[P]` (COST_INFRA §3).
- **Main limits:** local video generation is slow (≈ 210 GPU-seconds per output second on 6 GB), clips are 2–3 s long, and the keyless stock libraries rarely cover abstract or educational beats. These are capacity limits that a 24 GB+ GPU and Pexels/Pixabay keys remove, not design limits (§19).

## 2. Objectives

From the PDF brief (README §1.1):
1. Arabic text input with automatic semantic analysis, scene segmentation, a storyboard JSON and cinematic prompts.
2. Stock media retrieval with semantic reranking, not keyword matching.
3. At least one locally generated text-to-video clip and one image-to-video clip.
4. Character consistency across three scenes.
5. Arabic voiceover (plus English for Sample 04) and Arabic subtitles (RTL, correct shaping), burned in and exported as SRT/VTT.
6. Background music with ducking, automated FFmpeg composition, 720p export in 16:9, 9:16 and 1:1.
7. Scene-level regeneration, a FastAPI API and a Gradio UI.
8. Research, model comparison, cost and infrastructure reports, and a presentation.

All eight are met (README §10). Added at the client's request on 2026-12-04: ten more languages (README §12) and a server deployment package ([SERVER.md](SERVER.md)).

## 3. Technologies

| Layer | Choice | Why |
|---|---|---|
| Model servers | **Ollama** (LLM), **ComfyUI** (diffusion) | Each model runs as its own local HTTP server, so swapping a model means changing a config value or a workflow JSON, not code |
| Orchestration | Python 3.11, Pydantic schemas, one storyboard JSON per job | The storyboard is the job state: no database, and regenerating a scene means editing one entry |
| Composition | **FFmpeg** (libass + HarfBuzz, xfade, zoompan, sidechaincompress, loudnorm) | One deterministic render graph; libass shapes Arabic correctly |
| Interfaces | **FastAPI** (REST, OpenAPI at `/docs`) + **Gradio** UI mounted at `/ui` in the same process | One GPU means one worker queue; a second process would race it for VRAM |
| Deployment | Dockerfile + docker-compose (engine, Ollama, ComfyUI) | [SERVER.md](SERVER.md); files written, not yet built on Linux |

## 4. Open-source models

The full table of ten video model families (architecture, licence, resolution, VRAM, speed, fine-tuning) is in [MODEL_COMPARISON §2](MODEL_COMPARISON.md#2-video-generation-models-pdf-101). The open-source vs open-weight distinction matters commercially:

- **Open source (Apache/MIT):** Wan 2.1/2.2, CogVideoX-2B, Mochi 1, Open-Sora 2.0, FLUX.1-schnell, Qwen3, Piper, Chatterbox, faster-whisper, SigLIP. Safe for a SaaS.
- **Open weight, restricted:** LTX-Video/LTX-2 (bars products that compete with Lightricks), HunyuanVideo (excludes EU/UK/South Korea, MAU cap), CogVideoX-5B, SVD (revenue cap). Benchmark or preview only.
- **Non-commercial:** FLUX.1-dev, XTTS-v2, MMS-TTS. Benchmark only.

**Production stack chosen** (decision gate C1, README §12): Qwen3-8B · Wan 2.1 T2V-1.3B · Wan 2.2 TI2V-5B GGUF Q4 · SDXL 1.0 + IP-Adapter Plus · SigLIP-base · Piper (Chatterbox for Chinese, Japanese and Korean) · faster-whisper medium.

## 5. Commercial platforms

Researched from public documentation on 2026-11-30; no paid sign-ups. Details are in [MODEL_COMPARISON §4](MODEL_COMPARISON.md#4-commercial-platforms-pdf-11-status-checked-2026-11-30).

| Platform | Price per output second `[P]` | Note |
|---|---|---|
| Google Veo 3.1 | $0.05 (Lite) – $0.40 (Standard) | Quality leader, native audio |
| Runway Gen-4 / 4.5 | $0.05 – $0.12 | Editing workflow |
| Kling 3.0 | ~$0.084 | Motion realism |
| Luma Ray 3.2 | $0.045 – $0.24 | Image animation |
| Pika 2.5 | ~$0.04 | Effects |
| Hailuo / MiniMax | ~$0.01 – $0.03 | Cheapest |
| OpenAI Sora 2 | — | **API shut down 2026-09-24**; historical benchmark only |
| Pictory | $99/month for 600 min (API) | Stock-footage script-to-video, not generative: the closest analogue to our stock mode |

Our engine reproduces Pictory's pipeline (script → segmentation → stock → TTS → captions) with open components, and improves on it with semantic reranking and a generative fallback when no stock fits. HeyGen and Jogg (avatar and lip-sync tools) were studied as product references only.

## 6. Arabic evaluation

Method: `bench/eval_llm.py`, notebook [`01_llm_arabic_eval.ipynb`](../notebooks/01_llm_arabic_eval.ipynb). Same six inputs, same prompts, temperature 0.3, schema-constrained JSON. Recall = share of the PDF's expected elements found in the right analysis field `[M]`.

| Sample | Recall | Scenes | Note |
|---|---|---|---|
| 01 fisherman (AR) | **1.00** | 6 | All 9 PDF §3.1 elements |
| 02 old souk (AR, historical) | **1.00** | 6 | `content_type: historical`, speculation flagged |
| 03 water cycle (AR, educational) | 0.875 | 6 | Order check ✅ evaporation → condensation → rain → rivers |
| 04 explorer (EN) | **1.00** | 4 | |
| 05 honeybees (AR, 289 words) | **1.00** | 33 | Chunked storyboard; duration estimate 246 s vs 234 s real |
| 06 Salem (EN, character) | **1.00** | 4 | Identical character bible in every prompt |
| **Mean** | **0.979** | | |

**ALLaM-7B** (Arabic-first) produced **0 of 2** valid storyboards: it wrote the analysis in Arabic despite instructions, and its 4,096-token context is below the ~4.5k the storyboard call needs. Qwen3-8B stays.

**How meaning is preserved:** the narration and subtitles are always the original text, verbatim. The LLM only decides grouping, visuals and prompts. Validators catch the failure modes we saw: analysis written in Arabic, empty or meta prompts, merged scenes, test-sample examples leaking into outputs, and character references that don't resolve.

## 7. Model comparison

See [MODEL_COMPARISON.md](MODEL_COMPARISON.md): §2 video models, §3 image/LLM/speech/retrieval, §5 smoke tests `[M]`, §5.10 the 3-prompt × 5-model benchmark, §6 the decision.

## 8. Media retrieval evaluation

**Providers used:** Wikimedia Commons (video) and Openverse (photos), both keyless. Pexels has paused new API keys and Pixabay's key page was rate-limited; both integrations are implemented and switch on with a key in `.env`.

**Pipeline** (`engine/retrieve.py`):
1. Each scene's 2–3 English search queries go to each provider.
2. SigLIP scores the candidates against the scene's **description + full prompt**, not the keywords. A second pass scores extra frames for the top 6 videos.
3. A not-footage filter (SigLIP zero-shot plus a title blocklist) removes game captures, maps, charts and slides.
4. The winner is downloaded and **QA'd on the real file** (first, middle and last frames). If it fails, the next candidate is tried, up to 3; after that the scene falls back to AI.

**Calibration** (`notebooks/04_retrieval_rerank.ipynb`, 20 hand-labelled pairs): AUC **0.75**. A threshold of **0.04** gives 0.90 accuracy with **0 wrong accepts**. Irrelevant keyword hits rejected on Sample 03 include "spilling water on hot grill coal" for *water evaporating* (−0.090) and a star-formation simulation for *cloud formation*. Two wrong videos that passed on their thumbnails (a frozen drop and a 1951 newsreel) were caught by the QA on the downloaded file `[M]`.

**Finding:** supply, not ranking, is the bottleneck. The keyless libraries rarely hold cinematic footage of abstract beats. Half of Sample 03 and all 19 scenes of a Hindi finance text (`outputs/08_homeloan_hi`) fell back to AI.

## 9. Image-to-video (I2V)

**Wan 2.2 TI2V-5B, GGUF Q4_K_M**, through ComfyUI-GGUF `[M]`: 832×480, 49 frames at 24 fps (2.04 s), 20 steps. 246–358 s per clip, ≈ 120–180 GPU-seconds per output second, 5.9 GB peak. It keeps subject identity and composition from the SDXL keyframe. Weak spots are temporal: colour flicker in skies, and objects drifting in at the end of a clip. That's why QA scores the last frame too.

LTX-Video 2B I2V is ~11× faster with similar quality, but its licence keeps it out of the shipped pipeline. It's used for previews only.

## 10. Text-to-video (T2V)

**Wan 2.1 T2V-1.3B** `[M]`: 832×480, 33–49 frames at 16 fps, 30 steps. 451 s for 2.06 s (33 frames) and 619–659 s for 3.06 s (49 frames): ≈ **210 GPU-seconds per output second**, 5.2–5.7 GB peak. It has the best semantic adherence of the models that fit in 6 GB, and realistic texture, but little motion and small subjects.

The prompt study (MODEL_COMPARISON §5.6, `docs/img/prompt_study.jpg`) found:
- Camera and action words improve semantic adherence more than style words do.
- "35mm / film grain" is taken literally (black film borders), so a negative prompt is always sent.
- Backlight turns people into silhouettes.

The router rations T2V with `max_ai_clips` (default 2 per video).

## 11. Character consistency

Pipeline (`engine/generate.py`, Sample 06, `docs/img/consistency_06.jpg`):
1. Four SDXL reference candidates are generated from the character bible; SigLIP picks one, and a human can override it.
2. Each scene gets an SDXL + **IP-Adapter Plus** keyframe at **weight 0.6, start_at 0.2**.
3. Wan 2.2 animates each keyframe (I2V).
4. Last-frame chaining is used only for same-place continuations.

`[M]` result: the same boy across house → lane → garden, with stable identity within each clip and hair, scarf and sandals persisting across scenes. Starting the adapter at step 0 copied the reference photo (grey studio, same pose), so it now starts at 20%. Chaining every scene can never leave the first location.

**Limits:**
- Clothing semantics drift: a thobe became a shirt.
- Faces in wide shots are ~40 px, so identity there means silhouette and clothes.
- Keyframes inherit the reference's studio look.
- Scenes with **two** characters skip IP-Adapter, because one reference applied to the whole frame cloned the girl into the grandfather. The proper fix is regional IP-Adapter (roadmap).

## 12. Audio and subtitles

- **TTS:** Piper `ar_JO-kareem-medium` with its built-in diacritizer. Narration WER **0.00–0.10** across the Arabic samples, versus 0.37–0.43 without diacritics. Hand-written tashkeel is no better `[M]`. Chatterbox Arabic scored 0.12–0.41, so it was demoted. Piper runs on the CPU, leaving the GPU free.
- **TTS, STT and alignment are separate:** TTS makes speech. faster-whisper (STT) transcribes it for a WER check, and its word timestamps place every subtitle cue in the pause between two spoken words. No separate forced aligner is needed.
- **Subtitles:** SRT, VTT and ASS. Noto Naskh Arabic, connected and RTL via libass/HarfBuzz, with an RLM prefix so punctuation sits correctly. At most 42 characters × 2 lines. A cue never spans a sentence end.
- **Music:** CC0 track, `sidechaincompress` ducking under the voice, `loudnorm` to **−16 LUFS** (measured −16.1).
- **11 languages** (ar, en, he, ur, hi, es, pt, nl, zh, ja, ko), one `config.yaml` row each. Measured error rates are in [SERVER.md §5](SERVER.md#5-languages).

## 13. Composition architecture

`engine/compose.py`, FFmpeg through `subprocess`:
1. **Per scene:** scale and crop to 1280×720, 720×1280 or 720×720 at 24 fps. Video shorter than its narration is slowed (up to 1.5×), then ping-pong looped. Stills get a Ken Burns move whose direction follows `camera_movement`.
2. **Join:** `xfade` transitions (fade, dissolve, wipe or cut) start exactly at the scene boundaries.
3. **Audio:** narration at the scene offsets, plus looped and faded music, ducked under the voice and loudness-normalised.
4. **Burned-in layer:** ASS subtitles and the AI/stock corner labels share one libass pass. The SRT is also muxed as a soft, language-tagged track.
5. **Timeline contract:** video length = Σ scene durations = narration length. Compose fails loudly if the picture ends early. That guard was added after a clip rounded down to whole frames silently cut a video short.

## 14. Hardware

| Item | Measured `[M]` |
|---|---|
| GPU | RTX 3050 Laptop, 6 GB VRAM, driver 581.57 |
| Peak VRAM, every video model | 5.2–5.96 GB (ComfyUI streams weights from system RAM) |
| LLM | qwen3:8b Q4_K_M at `num_ctx` 6144: 6.3 GB, so 32% runs on the CPU; 12.6 tok/s |
| Rule | One heavy model at a time: Ollama `keep_alive: 0`, then ComfyUI `/free` between stages |
| Disk | ComfyUI weights 33 GB, engine models 0.8 GB, stock cache 0.14 GB, 25–182 MB per job |

On 6 GB the limit is **time, not memory**: every model fits, but a 30–40 s hybrid video takes 17–32 minutes end to end. COST_INFRA §4 maps the same stack onto 8–80 GB GPU tiers.

## 15. API

`api.py` (FastAPI). Interactive docs are at `/docs`, for integration from Laravel, Next.js or mobile backends.

| Endpoint | Purpose |
|---|---|
| `POST /jobs` · `GET /jobs/{id}` | Full run (queued); status, stage, progress %, scenes, timings, file links |
| `POST /jobs/{id}/scenes/{sid}/regenerate` | Redo one scene: new seed, prompt, source or narration. The others are untouched |
| `POST /jobs/{id}/compose` · `GET /jobs/{id}/download/{file}` | Re-compose; download MP4, SRT, VTT, WAV or JSON |
| `POST /analyze` · `POST /storyboard` | The LLM stages alone |
| `POST /generate/image` · `/generate/t2v` · `/generate/i2v` | Single generations |
| `POST /media/search` · `POST /voice` · `POST /subtitles` | Single steps |

One FIFO worker thread owns the GPU. The Gradio UI (`/ui`) submits to the same queue.

## 16. Benchmarks

`[M]`, 3 prompts × 5 models, identical settings ([MODEL_COMPARISON §5.10](MODEL_COMPARISON.md#510-local-model-benchmark-3-prompts--5-models-phase-8-m)):

| Model | s per output-s | VRAM peak | Quality / adherence / motion (1–5) |
|---|---|---|---|
| Wan2.1 T2V 1.3B | 193 | 5.7 GB | 3.7 / 3.0 / 2.0 |
| Wan2.2 TI2V 5B Q4 (I2V) | 217 | 5.8 GB | 3.0 / 3.7 / 3.0 |
| LTX-Video 2B T2V | 13 | 5.8 GB | 3.0 / 3.0 / 2.7 |
| LTX-Video 2B I2V | 12 | 5.7 GB | 3.3 / 3.7 / 3.3 |
| SDXL 1.0 (image) | 32 s per image | 5.3 GB | 3.7 / 3.7 / — |

End-to-end timings per sample: [COST_INFRA §1](COST_INFRA.md#1-measured-on-the-rtx-3050-6-gb-m).

## 17. Cost

See [COST_INFRA.md](COST_INFRA.md). In short:
- Hybrid mode costs **$0.13–0.73 per video** from 30 s to 10 min on a rented RTX 4090 `[P]`, because the T2V budget is capped per video.
- Laptop electricity is under ₹1 per video.
- Commercial generative APIs cost $1.20–6.00 per finished minute `[P]`.

## 18. Licensing

| Component | Licence | Commercial use |
|---|---|---|
| Wan 2.1 / 2.2, Qwen3, SigLIP, IP-Adapter, Chatterbox, faster-whisper | Apache-2.0 / MIT | ✅ |
| SDXL 1.0 | CreativeML OpenRAIL++-M | ✅ with its use restrictions |
| Piper voices | Per dataset (MIT, CC0, CC BY 4.0, Blizzard) | Check each dataset ([SERVER.md §5](SERVER.md#5-languages)); Hindi rohan also needs the IIT Madras EULA |
| Fonts (Noto) | OFL | ✅ |
| Music (Komiku "Balance") | CC0 | ✅ |
| Stock | CC0 / PD / CC BY / **CC BY-SA**, recorded per scene (`license`, `author`, `source_url`) | ✅. BY-SA makes the final video BY-SA; `allow_share_alike: false` drops those assets |
| LTX-Video | LTXV Open Weights | ❌ for a competing product: preview only |

## 19. Limitations

1. **Speed on 6 GB:** ≈ 210 GPU-seconds per output second for T2V, and ~4–5 min per I2V clip. Longer videos lean on stills with camera moves.
2. **Clip length:** Wan renders 2–3 s, so 5 s scenes are slowed or ping-pong looped.
3. **Stock supply:** the keyless libraries miss abstract and educational beats, and SigLIP-base doesn't see period or culture (a modern market passed for an "ancient souk"; saguaro cacti were picked for an Arab oasis).
4. **QA calibration:** SigLIP-base misses colour and time of day. The AI threshold (0.10) flags good landscapes for human review, so QA flags scenes; it doesn't decide alone.
5. **Consistency:** single-character identity holds; two characters in one frame swap clothing.
6. **Abstract texts and idioms:** spoken advice with no visual subject (the Hindi finance test) yields generic shots and an invented presenter who changes from scene to scene. In the rehearsal, the LLM read «أخواتها» (the jar's "sisters", meaning the other jars) as a character, and labelled a timeless craft story `historical`.
7. **Voices:** Arabic has a male Piper voice only. Hebrew and Urdu WER is 0.33–0.46, partly due to Whisper itself.
8. **Not built yet:** the Docker images haven't been built on a Linux server (no Docker on the dev laptop).

## 20. Security

- **Secrets:** API keys only in `.env` (gitignored). `.env.example` has empty placeholders. Git history checked: no key values ever committed.
- **Access:** `API_KEY` → `X-API-Key` on every route (constant-time compare), and the same key protects the UI login. `app.py` refuses a non-local bind without a key.
- **Input limits:** text ≤ 20,000 characters, job ids `[A-Za-z0-9_-]{1,64}`, bounded request fields, I2V uploads re-encoded through PIL.
- **Path sanitising:** downloads are resolved and confined to the job folder.
- **Licence tracking:** every stock asset records its provider, licence, author and URL in `storyboard.json`.
- **No PII in logs:** logs hold job ids, stages and timings; the text stays in the job folder. Only short English search phrases leave the server, for stock search. `mode: all_ai` makes zero outside calls.
- **Supply chain:** ComfyUI and custom nodes are pinned to commits, model files are fixed downloads, and Python packages are pinned in `requirements.txt`.

## 21. Architecture

```
text ─► [1] analysis (Qwen3-8B, Ollama) ─► [2] storyboard JSON (clauses → scenes, English prompts, character bibles)
     ─► [3] router per scene ──┬─ stock video/photo (Commons/Openverse/Pexels/Pixabay + SigLIP rerank + QA on file)
                               ├─ AI still + Ken Burns (SDXL)
                               ├─ keyframe → I2V for recurring characters (SDXL + IP-Adapter → Wan 2.2)
                               └─ T2V (Wan 2.1), budgeted
     ─► [4] QA (SigLIP first/middle/last frame) ─► [5] voice per scene (Piper/Chatterbox) + Whisper WER + word times
     ─► [6] subtitles (SRT/VTT/ASS, RTL/CJK) ─► [7] FFmpeg compose (xfade, labels, ducking, −16 LUFS, burn-in)
     ─► outputs/<job>/ final_16x9.mp4 (+9:16, 1:1) · subs.srt/.vtt · narration.wav · storyboard.json · timings.json
```

Modes: `hybrid` (default), `stock_only`, `all_ai`, `i2v_only`, `fast_demo` (stock + SDXL stills, no video models: ~10 min). Every routing decision is written to `route_reason`.

## 22. Roadmap

| Horizon | Work |
|---|---|
| **30 days** | A 24 GB GPU server (RTX 4090 / L40S) running the Docker stack. Pexels + Pixabay keys. Wan 2.1/2.2 at 81 frames (5 s clips, no looping). A stronger QA scorer (SigLIP-large) with period and culture words. Second-language subtitles via LLM translation |
| **60 days** | **Wan 14B at 720p** (fp8, 24–48 GB). **LoRA per recurring character**, plus regional IP-Adapter for two-person scenes. **WhisperX word-level karaoke subtitles.** Subject-aware 9:16/1:1 cropping |
| **90 days** | **Remotion templates** for titles and brand cards. Multi-GPU workers behind a load balancer with shared job storage. **Multi-tenant SaaS:** accounts, quotas, billing and per-tenant asset libraries |

## 23. Recommendations

1. **Ship hybrid as the default.** It gives the best measured balance: stock where it fits (fast, real), I2V where identity matters, and a capped T2V budget for what neither covers. Projected cost is ~$0.17 per finished minute on an RTX 4090 against $1.20–6.00 for commercial APIs (COST_INFRA §5).
2. **Move rendering to a 24 GB+ GPU** before customers use it. 6 GB is a proof of capability, not a production tier.
3. **Get Pexels/Pixabay keys.** Stock coverage is the cheapest quality lever we measured.
4. **Keep a human in the loop** for flagged scenes. The per-scene regenerate button is the recovery path, at about one minute per scene in `fast_demo`.
5. **Keep the licence discipline:** Apache/MIT defaults, LTX only for previews, ShareAlike stock switchable off.
