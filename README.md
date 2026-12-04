# Grids AI Cinematic Engine — Master Plan

> **This README is the only reference for the project.** Every task, decision and deliverable is listed here.
> If something isn't in this file, it is out of scope until it is added to the **Decisions Log** (§12) or the **Parking Lot** (§13).

**Goal:** turn Arabic or English text into a cinematic MP4 (storyboard → visuals → Arabic voice → synced subtitles → composed video). The system is open-source first and self-hosted, and stock footage is clearly labelled.
**Deadline:** 5 working days. **Hardware:** RTX 3050 Laptop, 6 GB VRAM, 16 GB RAM, i5-13th gen, Windows 11. **Local only.**

---

## 0. Ground Rules (read before every session)

1. **Check the current phase's checkpoint before starting new work.** Don't start phase N+1 until checkpoint N is green, or a fallback is logged in §12.
2. **Timebox.** If a task overruns its budget by more than 50%, switch to the listed **Fallback** and log it.
3. **One GPU model at a time.** 6 GB of VRAM can't hold the LLM and a diffusion model together. Unload between stages: Ollama `keep_alive: 0`, then ComfyUI `POST /free`.
4. **The GPU never idles overnight.** Queue AI renders before you sleep (Days 1–4).
5. **Commercially usable licences only for the default pipeline.** Non-commercial models (XTTS-v2, FLUX.1-dev and similar) may appear *only* as benchmarks and must be marked as such.
6. **AI footage and stock footage are always labelled**, both in the storyboard JSON (`source_type`) and on screen as a small corner tag.
7. **Measured ≠ projected.** Every number in the reports carries a `[M]` (measured on this laptop) or `[P]` (projected) tag.
8. **No secrets in git.** API keys go only in `.env`, which is gitignored. `.env.example` is committed.
9. **The user commits at every checkpoint** with the message `checkpoint: C<n> <name>`. Claude never runs `git commit`; it says when a checkpoint is ready.

---

## 1. What We Build (scope freeze)

### 1.1 Must have (the PDF's §13.1 minimum prototype plus mandatory conditions)
- [x] Arabic text input, with automatic semantic analysis, scene segmentation, a storyboard JSON and cinematic prompts
- [x] Stock media retrieval with **semantic reranking**, not keyword-only matching
- [x] **At least one locally generated T2V clip**, from self-hosted inference
- [x] **At least one Image-to-Video clip**
- [x] Character consistency across **3 scenes** (Test Sample 06)
- [x] Arabic voiceover, plus English voiceover for Sample 04
- [x] Arabic subtitles (RTL, correct shaping), burned in and exported as SRT and VTT
- [x] Background music with ducking under narration
- [x] Automated FFmpeg composition, with 720p MP4 export in 16:9, 9:16 and 1:1
- [x] Scene-level regeneration (one scene, without re-running the whole video)
- [x] FastAPI endpoints and a Gradio UI
- [x] Research report, model comparison, cost and infrastructure report, and a presentation

### 1.2 Out of scope (documented as research or roadmap only)
1080p+ AI generation, 14B+ video models (Wan 14B, HunyuanVideo, Mochi, SkyReels-V2-14B), LoRA training, multi-tenant SaaS, auth/billing, a production UI, and a full long-form video for Sample 05 (we produce only a representative segment).

---

## 2. Architecture (matches the provided diagram)

```
Arabic/English text
  → [1] Semantic Analysis (local LLM, Ollama)          engine/analyze.py
  → [2] Storyboard + cinematic prompts (JSON schema)    engine/analyze.py + engine/schema.py
  → [3] Scene Router (quality · relevance · cost)       engine/router.py
        ├─ Mode A  Text-to-Video  (Wan2.1-1.3B / LTX-Video, ComfyUI)   engine/generate.py
        ├─ Mode B  Stock media    (Pexels/Pixabay + SigLIP rerank)     engine/retrieve.py
        └─ Mode D  Image→Video    (SDXL keyframe → I2V model)          engine/generate.py
        (Mode C Hybrid = the router mixing A/B/D per scene)
  → [4] Consistency (character bible + IP-Adapter ref + fixed seeds + last-frame chaining)
  → [5] QA (SigLIP score of chosen visual vs scene prompt; reject/regenerate)
  → [6] Voice (TTS per scene) → exact durations          engine/voice.py
  → [7] Subtitles (SRT/VTT/ASS from per-scene timing)     engine/subtitles.py
  → [8] Composition (FFmpeg: normalize, Ken Burns, xfade, music ducking, loudnorm, burn subs, labels)  engine/compose.py
  → [9] Export: MP4 (16:9/9:16/1:1) · SRT · VTT · WAV · storyboard.json   outputs/<job_id>/
API: api.py (FastAPI) · UI: app.py (Gradio) · Orchestrator/CLI: engine/pipeline.py
```

**Key design choices**
- **Each AI model runs as its own local server.** Ollama serves the LLM and ComfyUI serves the diffusion models. Python calls both over HTTP, so swapping a model means changing a config value or a workflow JSON, not code (this satisfies PDF §12.1).
- **Narration drives timing.** Each scene's TTS audio length sets that scene's duration, and subtitle timings are derived directly from it. faster-whisper is used only as a QA check (it transcribes the narration and computes WER against the source text). This is how the system separates TTS, STT and alignment, as PDF §8.2 asks.
- **The job state lives in the storyboard JSON** at `outputs/<job_id>/storyboard.json`, so there is no database. Regenerating a scene means editing that scene, re-rendering it and re-composing.
- **A single GPU worker** runs as an in-process FIFO queue in the API, because there is only one GPU.

---

## 3. Model Stack (fits 6 GB VRAM; verify each in Phase 1)

| Role | Primary (commercial-OK) | Fallback | Benchmark only |
|---|---|---|---|
| LLM (analysis/storyboard) | **Qwen3-8B Q4_K_M** via Ollama (Apache-2.0). If a newer Qwen ≤6 GB is on Ollama, record its exact tag | Qwen3-4B / Gemma 3 4B | ALLaM-7B (Arabic-focused), Claude/GPT for quality reference |
| Text-to-Video | **Wan2.1-T2V-1.3B** (Apache-2.0), 832×480, 33–49 frames, ComfyUI with offload | **LTX-Video 2B distilled** (fast; check LTXV licence revenue cap) | CogVideoX-2B (Apache-2.0) |
| Image-to-Video | **Wan2.2-TI2V-5B GGUF Q4** (Apache-2.0) via ComfyUI-GGUF | LTX-Video I2V → SVD-XT (Stability Community Licence) | AnimateDiff |
| Image generation | **SDXL base 1.0** (OpenRAIL++) + **IP-Adapter Plus** for character keyframes | FLUX.1-schnell GGUF Q4 (Apache-2.0) | FLUX.1-dev (non-commercial) |
| Media rerank | **SigLIP** `google/siglip-base-patch16-224` (Apache-2.0) | OpenCLIP ViT-B-32 | — |
| TTS (Arabic + English) | **Piper** `ar_JO-kareem-medium` / `en_US-lessac-medium` (MIT, CPU) *(changed in Phase 1, see §12)* | **Chatterbox Multilingual** (MIT), expressive mode, WER-gated | XTTS-v2 (non-commercial), ElevenLabs, Amazon Polly |
| STT / alignment QA | **faster-whisper** `small`/`medium` (MIT) | WhisperX (BSD) | Montreal Forced Aligner (documented only) |
| Composition | **FFmpeg full build** (gyan.dev, with libass + HarfBuzz) | MoviePy | Remotion (documented only) |
| Stock media | **Pexels API**, **Pixabay API** (code ready; no keys yet, see §12) | **Openverse** (photos), **Wikimedia Commons** (video): keyless, used in Phase 4 | Getty/Shutterstock (paid; documented only) |
| Music/SFX | Pixabay Music/SFX, Freesound CC0 | YouTube Audio Library (check terms) | — |
| Arabic font | Noto Naskh Arabic / Amiri (OFL) | Cairo (OFL) | — |

> Licence notes are a starting point. Confirm each on its HF model card or repo during Phase 1, and record the licence and check date in `docs/MODEL_COMPARISON.md`.

---

## 4. Repository Layout (keep it this small)

```
grids-ai-cinematic-engine/
├─ README.md                  ← this plan (single source of truth)
├─ requirements.txt
├─ setup_models.sh            ← resumable download of all ComfyUI model weights (+ `fonts`: CJK subtitle font)
├─ Dockerfile, docker-compose.yml, deploy/comfyui.Dockerfile   ← server deployment (docs/SERVER.md)
├─ bench/smoke.py             ← Phase 1 smoke tests → bench/results.jsonl (phase3/4/5/8/9 .py: per-phase evidence; phase9_cost.py: cost tables)
├─ .env.example               ← PEXELS_API_KEY=, PIXABAY_API_KEY=
├─ .gitignore                 ← .env, outputs/, models/, cache/
├─ config.yaml                ← mode, max_ai_clips, rerank/QA thresholds, allow_share_alike
├─ engine/
│  ├─ schema.py               ← Pydantic: Analysis, Character, Scene, Storyboard
│  ├─ analyze.py              ← language detection, clauses, LLM calls + system prompts
│  ├─ router.py               ← per-scene mode selection
│  ├─ retrieve.py             ← Pexels/Pixabay/Commons/Openverse search, SigLIP rerank + not-footage filter, cache, licences, QA
│  ├─ generate.py             ← ComfyUI client: T2I, T2V, I2V; unload/free
│  ├─ voice.py                ← TTS per scene, durations, Whisper QA
│  ├─ subtitles.py            ← SRT / VTT / ASS writers, RTL + CJK line-wrapping
│  ├─ compose.py              ← FFmpeg graph: clips, Ken Burns, xfade, audio mix, burn subs
│  └─ pipeline.py             ← orchestration + CLI: python -m engine.pipeline samples/inputs/01.txt
├─ api.py                     ← FastAPI (X-API-Key auth when API_KEY is set)
├─ app.py                     ← Gradio UI
├─ comfy_workflows/           ← API-format JSON: t2i_sdxl.json, t2i_ipadapter.json, t2v_wan.json, i2v.json
├─ notebooks/                 ← 01_llm_arabic_eval, 02_video_models_bench, 03_consistency_i2v, 04_retrieval_rerank
├─ samples/
│  ├─ inputs/                 ← 01_fisherman_ar.txt … 06_character.txt
│  └─ storyboards/            ← generated storyboard JSONs (committed)
├─ assets/                    ← fonts/, music/ (licence file per asset), logo.png
├─ docs/
│  ├─ REPORT.md               ← Deliverable 01 (technical research document)
│  ├─ MODEL_COMPARISON.md     ← Deliverable 02
│  ├─ SERVER.md               ← dedicated-server deployment, modules, API usage, languages, sync
│  ├─ COST_INFRA.md           ← Deliverable 06
│  └─ PRESENTATION.md         ← Deliverable 07 outline / slides source
└─ outputs/                   ← gitignored; final videos linked from README §11
```

---

## 5. Storyboard JSON Contract (PDF §3.2, which every module reads and writes)

```json
{
  "job_id": "01_fisherman",
  "language": "ar",
  "style": "cinematic realism",
  "aspect_ratio": "16:9",
  "analysis": {
    "summary": "...", "time_of_day": "early morning / dawn", "period": "contemporary",
    "locations": ["coastal village", "seaside"], "objects": ["fishing nets", "wooden boat"],
    "lighting": "golden sunrise", "mood": "calm, peaceful", "actions": ["leaves house", "walks to boat", "sails"],
    "content_type": "narrative | educational | historical | commercial",
    "speculative_notes": "only for historical content: what is inferred, not documented"
  },
  "characters": [
    {"id": "fisherman", "bible": "Arab man ~50, weathered tan skin, short grey beard, white kufi cap, faded blue thobe rolled at sleeves, leather sandals",
     "seed": 421337, "reference_image": "outputs/01_fisherman/char_fisherman.png"}
  ],
  "scenes": [
    {
      "id": "S01",
      "source_text": "مع بزوغ الفجر، خرج الصياد من منزله الصغير المطل على البحر",
      "description": "Wide shot of a small coastal village at dawn",
      "prompt": "cinematic wide shot, small whitewashed coastal village at dawn, golden sunrise over calm sea, soft mist, 35mm, shallow haze, photorealistic",
      "negative_prompt": "text, watermark, modern city, cars, distorted faces",
      "characters": [], "location": "coastal village", "environment": "seaside",
      "actions": [], "camera_angle": "wide / eye level", "camera_movement": "slow dolly in",
      "lighting": "golden hour, backlit", "atmosphere": "calm",
      "duration_s": 5.0, "narration": "مع بزوغ الفجر…", "subtitle": "مع بزوغ الفجر…",
      "transition": "fade", "search_queries": ["coastal village sunrise", "fishing village dawn sea"],
      "required_assets": ["establishing shot"],
      "source_type": "stock_video | ai_video | ai_image_i2v | ai_image_kenburns | stock_image",
      "provider": "pexels:123456 | wan2.1-t2v-1.3b",
      "license": "Pexels License", "qa_score": 0.0, "asset_path": null, "audio_path": null
    }
  ]
}
```

---

## 6. Phase-by-Phase Plan

> Each phase has: **Tasks → Checkpoint (exit criteria) → Fallback**. Times are budgets, not targets.

### PHASE 0 — Environment Setup  *(Day 1, 0:00–3:00)*
1. Windows prep: plug in the laptop, select the *Performance* power profile, update the NVIDIA driver, and set the **page file to 32 GB** (needed for CPU offload with 16 GB RAM). Free about **120 GB** of disk for models.
2. Install Git, **Python 3.11**, **FFmpeg full build** (gyan.dev; check `ffmpeg -filters | findstr "ass xfade zoompan sidechaincompress loudnorm"`), Ollama for Windows, and **ComfyUI portable** (NVIDIA build) plus **ComfyUI-Manager** and **ComfyUI-GGUF**.
3. `git init`, then create the §4 skeleton, `.gitignore`, `.env.example`, `requirements.txt`:
   `torch` (CUDA build), `fastapi uvicorn gradio pydantic pyyaml requests python-dotenv transformers pillow faster-whisper chatterbox-tts piper-tts jupyterlab`
4. Create the venv, `pip install -r requirements.txt`, and verify `torch.cuda.is_available()`.
5. Get free API keys for **Pexels** and **Pixabay** and put them in `.env`.
6. Start model downloads in the background (they run during Phase 1):
   `ollama pull qwen3:8b` · Wan2.1-T2V-1.3B (Comfy repackaged fp16/fp8 + umt5 fp8 text encoder + VAE) · Wan2.2-TI2V-5B GGUF Q4 · LTX-Video 2B distilled · SDXL base + IP-Adapter Plus SDXL + CLIP-ViT-H image encoder · SigLIP base.
7. Write the six sample inputs to `samples/inputs/` (Samples 01–04 and 06 from the PDF, plus a 250–400 word Arabic text for 05; a water-cycle or "Ibn Battuta" style passage works).

**✅ Checkpoint C0 — Environment**
- [x] `nvidia-smi` shows the RTX 3050 and `torch.cuda.is_available() == True`
- [x] `ffmpeg` has libass, xfade, zoompan, sidechaincompress and loudnorm
- [x] `ollama run qwen3:8b "مرحبا"` replies in Arabic
- [x] ComfyUI opens at `http://127.0.0.1:8188`
- [x] Repo initialized and first commit `checkpoint: C0 environment` made
**Fallback:** if the CUDA torch install fails, use the version matching the installed driver (`cu121`/`cu124`). If disk is short, skip LTX and Wan2.2 for now and keep Wan2.1-1.3B and SDXL.

---

### PHASE 1 — Research & Model Smoke Tests  *(Day 1, 3:00–8:00, plus an overnight render)*
1. **Smoke test every primary and fallback model on this laptop**, one at a time. Use a fixed prompt (*"cinematic wide shot of a fisherman walking on a beach at sunrise"*) and record VRAM peak, wall time, resolution and frames:
   - SDXL 1024×576 image (target under 90 s)
   - Wan2.1-1.3B T2V at 832×480 with 33 frames (target under 20 min)
   - LTX-Video 2B T2V at 768×512 (target under 5 min)
   - Wan2.2-TI2V-5B GGUF I2V from the SDXL image (target under 25 min) → if it OOMs or is too slow, use LTX I2V, then SVD-XT
   - Chatterbox: Arabic sentence → WAV; Piper `ar_JO-kareem` → WAV
2. Export each working ComfyUI graph in **API format** to `comfy_workflows/`.
3. Start `docs/MODEL_COMPARISON.md`. Fill in the PDF §10.1 table for all ten model families (architecture, weights, code, licence, commercial restrictions, T2V/I2V, max duration, resolution, VRAM, speed, fine-tuning, deployment complexity). Mark which ones were **tested `[M]`** and which come from **documentation `[P]`**. Add the commercial platforms table (§11: Veo, Runway, Kling, Luma, Sora, Pika, Hailuo, Seedance, Pictory), covering availability, API, pricing **with the date checked** and terms. Research only; don't buy anything.
4. **Decision gate:** fill in §12 with the chosen T2V, I2V, image and TTS models.
5. **Overnight render #1:** queue Wan/LTX T2V for 4–6 prompts from Sample 01 and Sample 04 (a simple Python loop calling the ComfyUI API).

**✅ Checkpoint C1 — Models chosen**
- [x] At least one T2V model produced a clip locally (**covers mandatory self-hosted inference**)
- [x] At least one I2V model produced a clip locally
- [x] Arabic TTS produced intelligible audio
- [x] §12 Decisions Log is filled in and the overnight queue is running
**Fallback:** if no I2V model fits, use SVD-XT through diffusers with `enable_model_cpu_offload()` and `decode_chunk_size=2`. If Wan T2V is too slow, LTX becomes primary and Wan is used for one hero clip only.

---

### PHASE 2 — Arabic Understanding & Storyboard  *(Day 2, 0:00–4:00)*
1. `engine/schema.py`: Pydantic models exactly as in §5.
2. `engine/analyze.py`, as two LLM calls through the Ollama `/api/chat` endpoint with `format=<JSON schema>`, `temperature 0.3` and thinking disabled:
   - **Call 1, analysis.** Takes the full text and returns `analysis` plus a `characters` bible. The system prompt says: understand MSA and dialects; keep Arabic names and places; extract time, location, environment, objects, lighting, mood, actions, period and content type; for historical text, put inferences in `speculative_notes` and never present them as fact.
   - **Call 2, storyboard.** Takes the text, the analysis and target settings (duration, aspect ratio, style) and returns `scenes[]`. Rules: one scene per meaningful beat (aim for 5–8 scenes for 30–45 s); `source_text` is quoted verbatim; `narration` is in the source language; `prompt` is an **English** cinematic prompt that **includes the full character bible text** for any character present; the camera, lighting and transition vocabulary come from a fixed list; plus 2–3 English `search_queries`.
   - Validate with Pydantic. On failure, retry once with the validation error appended.
   - **Long text (Sample 05):** split into about 120-word chunks on sentence boundaries, run Call 2 per chunk using the shared analysis, then renumber the scenes and estimate total duration (Arabic speech ≈ 2.2–2.6 words/s; measure the real rate in Phase 5).
   - After the calls, unload the model (`keep_alive: 0`).
3. Run all six samples and save the results to `samples/storyboards/`.
4. `notebooks/01_llm_arabic_eval.ipynb`: score each sample against the PDF's expected elements. For example, the fisherman sample must yield dawn, fisherman, coastal village, nets, wooden boat, golden sunrise, calm. Report recall % per sample, compare Qwen3-8B vs one alternative on the same inputs, and record timing.

**✅ Checkpoint C2 — Storyboards**
- [x] All six samples produce valid storyboard JSON
- [x] The Sample 01 analysis contains **all 9 expected elements** from PDF §3.1
- [x] The Sample 02 output has `speculative_notes` filled in
- [x] The Sample 03 scenes follow evaporation → condensation → clouds → rain → return to rivers, in order
- [x] Commit `checkpoint: C2 storyboard` (user)
**Fallback:** if Qwen3-8B JSON fails more than 20% of the time, use the Ollama `format` schema with a smaller per-call scope (one scene per call). If the Arabic analysis is poor, try ALLaM-7B or Qwen3-14B Q3 (slow, offloaded) for analysis only.

---

### PHASE 3 — Visual Generation & Character Consistency  *(Day 2, 4:00–8:00, plus overnight render #2)*
1. `engine/generate.py`: a ComfyUI client (`POST /prompt` → poll `/history/{id}` → download from `/view`), plus `free()` → `POST /free {"unload_models": true}`. Functions: `t2i(prompt, neg, seed, w, h)`, `t2i_ref(prompt, ref_img, seed)` (IP-Adapter), `t2v(prompt, neg, seed, frames)`, `i2v(image, prompt, frames, motion)`. Each one patches the prompt, seed and size into the workflow JSON.
2. **Character consistency pipeline (Sample 06 and any scene with a recurring character):**
   1. Generate a **character reference** from the bible with SDXL at a fixed seed (front-facing, neutral background), then pick the best of 4.
   2. For each scene, generate a **keyframe** with SDXL + IP-Adapter Plus (weight 0.6–0.8) using that reference, with the same bible text and seed family.
   3. Run **I2V** on each keyframe (low motion) to get a clip.
   4. If scenes are continuous, use the **last frame** of clip N as the I2V start of clip N+1.
3. Run the Sample 06 three-scene demo: *standing outside a traditional house → walking through a village → reaching a garden.* Save a side-by-side contact sheet of the reference and the three scene frames.
4. **Cinematic prompt study (PDF §3.5):** use the same scene with 4 prompt variants (plain / + camera move / + lighting & lens / + negative prompt) and save the outputs in a grid for the report.
5. **Overnight render #2:** AI clips for every scene the router (Phase 4) will give to AI in Samples 01, 04 and 06. If the router isn't ready yet, render one hero scene per sample.

**✅ Checkpoint C3 — Generation**
- [x] `t2i`, `t2v` and `i2v` are callable from Python with no manual ComfyUI clicks (`engine/generate.py`; CLI `python -m engine.generate <storyboard.json>`)
- [x] Sample 06: three clips of the same character, contact sheet saved (`docs/img/consistency_06.jpg`), observed limits written down (`docs/MODEL_COMPARISON.md` §5.5)
- [x] Prompt-study grid saved (`docs/img/prompt_study.jpg`, findings in §5.6)
- [x] Commit `checkpoint: C3 generation`
**Fallback:** if IP-Adapter drifts too much, use one keyframe plus I2V with three different camera/motion prompts and last-frame chaining. If I2V is too slow, use the keyframe with a Ken Burns effect (in Phase 6) and keep one real I2V clip for the demo.

---

### PHASE 4 — Media Retrieval & Scene Router  *(Day 3, 0:00–3:00)*
1. `engine/retrieve.py`:
   - Search **Pexels** (videos + photos) and **Pixabay** (videos + photos) with each scene's `search_queries`, at most 10 results per provider per query, filtered by orientation for the aspect ratio.
   - **Semantic rerank:** download thumbnails (for video, use the preview image plus 2 extra frames grabbed with ffmpeg from the preview file), embed with **SigLIP**, and score cosine similarity against the scene's full English `prompt`/`description`, **not the keywords**. Average the frames for video.
   - Reject candidates below `rerank_threshold` (start at 0.10 for SigLIP and calibrate on 20 hand-labelled pairs in a notebook cell). Penalise asset IDs already used in this job so nothing repeats.
   - Download the winner to `cache/<provider>/<id>.<ext>` and record `provider`, `id`, `url`, `author`, `license` and `qa_score` in the scene.
2. `engine/router.py` (rule-based, explainable):
   - The scene has a recurring character → `ai_image_i2v` (consistency matters)
   - Otherwise, the best stock score is at least the threshold → `stock_video` (cheapest and fastest)
   - Otherwise, AI clips used so far are below `max_ai_clips` → `ai_video` (T2V)
   - Otherwise → `ai_image_kenburns` (SDXL image plus a camera move; cheap)
   - Write the reason to `scene.route_reason`. Modes A/B/C/D map to config presets: `all_ai`, `stock_only`, `hybrid` (default), `i2v_only`.
3. QA pass: SigLIP-score every final visual (AI or stock) against the scene prompt and flag scenes below the threshold for regeneration.

**✅ Checkpoint C4 — Retrieval & routing**
- [x] For Sample 03 (water cycle), every scene gets a relevant stock asset or a justified AI fallback, checked by eye (`docs/MODEL_COMPARISON.md` §5.8)
- [x] At least one irrelevant keyword hit is **shown being rejected** by the reranker (`docs/img/rerank_03_water_cycle_ar.jpg`, `bench/rerank_rejected_03.txt`)
- [x] Licence and provider recorded for every stock asset (`license`, `provider`, `author`, `source_url` in `outputs/<job>/storyboard.json`)
- [x] Commit `checkpoint: C4 retrieval`
**Fallback:** if Pixabay API approval is pending, use Pexels only and document Pixabay.

---

### PHASE 5 — Voice & Subtitles  *(Day 3, 3:00–5:00)*
1. `engine/voice.py`:
   - TTS per scene (`scene.narration`) → `audio/S01.wav`. Arabic uses Chatterbox `language_id="ar"`, with Piper as fallback. English uses Chatterbox or Piper `en_US`. Voice and gender come from config, and speed is set with `atempo` in ffmpeg if the model has no speed parameter.
   - Text normalisation: digits → Arabic words when needed, plus a small **pronunciation map** in `config.yaml` for names and places (e.g. adding tashkeel to ambiguous names). Test with and without diacritics and note the results.
   - Set `scene.duration_s = max(audio_len + 0.4, min_scene_s)`.
   - QA: run faster-whisper on the concatenated narration → WER against the source text, logged in the report.
2. `engine/subtitles.py`:
   - Split each scene's subtitle into chunks of about 42 characters and at most 2 lines, at word or punctuation boundaries. Spread the scene's audio time across the chunks in proportion to character count.
   - Write **SRT**, **VTT** and **ASS**. The ASS style uses `Noto Naskh Arabic` with a semi-transparent box, configurable font, size, colour and position. Prefix lines with RLM (`U+200F`) so punctuation sits correctly in RTL.
   - Second-language subtitles (PDF §7.4): an optional LLM translation of the subtitles → second SRT/VTT, covering the Arabic-narration-with-English-subtitles combination and the reverse.

**✅ Checkpoint C5 — Audio & subs**
- [x] Sample 01 Arabic narration is natural enough, with the WER recorded (WER **0.082**, `outputs/01_fisherman_ar/narration.wav`; tashkeel study in `docs/MODEL_COMPARISON.md` §5.9)
- [x] SRT, VTT and ASS files render correctly (the Arabic is connected and RTL: burned frame ✓ `docs/img/subs_01_fisherman_ar_burned.jpg`; VLC soft-sub ✓ 2026-12-02, test file `outputs/01_fisherman_ar/subs_test.mkv`)
- [x] Commit `checkpoint: C5 voice-subs`
**Fallback:** if Chatterbox Arabic quality is poor or it uses too much VRAM, switch to Piper Arabic (CPU) and document the quality gap against an ElevenLabs sample.

---

### PHASE 6 — Composition & First End-to-End Video  *(Day 3, 5:00–8:00)*  ← **MILESTONE**
1. `engine/compose.py` (FFmpeg through `subprocess`, one normalisation pass per scene and then one final pass):
   - **Per scene:** scale/crop to the target resolution (1280×720, 720×1280 or 720×720), 24 fps, yuv420p. Video shorter than the narration gets stretched with `setpts` (up to 1.5×), then ping-pong looped. Images get **Ken Burns** via `zoompan` (the direction follows `camera_movement`). Add a small corner label: `AI-generated · Wan2.1` / `Stock · Pexels — <author>`.
   - **Join:** `xfade` between scenes (fade/dissolve/wipe from `scene.transition`, 0.5 s), plus optional opening and closing title cards and a logo watermark.
   - **Audio:** narration concatenated with scene offsets, music looped and faded in/out, `sidechaincompress` ducking under the narration, optional ambient SFX per scene, and `loudnorm` to −16 LUFS.
   - **Subtitles:** burn the ASS file via the `ass=` filter with `fontsdir=assets/fonts`, and also mux a soft subtitle track.
   - **Outputs:** `final_16x9.mp4` (plus 9:16 and 1:1 on request), `subs.srt`, `subs.vtt`, `narration.wav`, `storyboard.json`.
2. `engine/pipeline.py`: `run(text, settings) → job_id`, running analyze → route → retrieve/generate → QA → voice → subtitles → compose, with each stage's timing written to `outputs/<job>/timings.json` (this feeds the cost report). Plus `regenerate_scene(job_id, scene_id, overrides)`, which re-runs only that scene's visual or voice and then re-composes.

**✅ Checkpoint C6 — END-TO-END MILESTONE (the most important checkpoint)**
- [x] `python -m engine.pipeline samples/inputs/01_fisherman_ar.txt` → a 30–45 s MP4 with no manual steps (`outputs/01_fisherman_ar/final_16x9.mp4`, 37.1 s; the run resumed the Phase 4 storyboard and rendered the missing S06 T2V in 611 s; −16.1 LUFS measured)
- [x] It has visuals that match the meaning, an Arabic voice, synced Arabic subtitles, ducked music, transitions and labels (frames checked; reviewed by the user, 2026-12-03)
- [x] Regenerating one scene works without redoing the others (`--regenerate 01_fisherman_ar S04`: 35 s, new stock pick; every other scene's visual and audio is byte-identical. `--narration … --voice-only` re-voices only that scene)
- [x] Commit `checkpoint: C6 end-to-end` (a23bc1c) · [ ] tag `v0.1` (user)
**Fallback:** if `xfade` chains fail, use the concat demuxer with hard cuts plus `fade` in and out per scene. Ship first, polish later.

---

### PHASE 7 — API & UI  *(Day 4, 0:00–2:30)*
1. `api.py` (FastAPI), with one background worker thread and a `queue.Queue`:
   `POST /analyze` · `POST /storyboard` · `POST /jobs` (full run) · `GET /jobs/{id}` (status, stage, progress %) · `POST /jobs/{id}/scenes/{sid}/regenerate` · `POST /generate/image` · `POST /generate/t2v` · `POST /generate/i2v` · `POST /media/search` · `POST /voice` · `POST /subtitles` · `POST /jobs/{id}/compose` · `GET /jobs/{id}/download/{file}`. OpenAPI docs at `/docs` cover integration with Laravel, Next.js and mobile.
2. `app.py` (Gradio): a text box (RTL), language, style, aspect ratio, mode (hybrid / stock_only / all_ai / fast-demo), duration and voice. It shows a storyboard table, scene thumbnails with source badges, a regenerate button per scene and the final video with download links. Gradio calls `engine.pipeline` directly.
3. **Fast-demo mode** for the live test with unseen Arabic text: `max_ai_clips=0` or `1` (stock plus SDXL Ken Burns), target under 10 min end-to-end. The pre-rendered AI samples are shown alongside.

**✅ Checkpoint C7 — Interfaces**
- [x] A Swagger `/docs` full-job run succeeds; status polling shows the stages (`POST /jobs` over HTTP on unseen Arabic text, `fast_demo`: 556 s, polling showed analyze → route_retrieve → render → voice → voice_qa → compose; job `c7_palm_grove_ar`)
- [x] The Gradio UI runs a full Arabic job and regenerates one scene (new Arabic text, `fast_demo`: 502 s, 27.5 s video, WER 0.03; S03 of `c7_palm_grove_ar` regenerated from the UI in 61 s, QA 0.047 → 0.126, other scenes byte-identical)
- [x] Commit `checkpoint: C7 api-ui` (7a9686f)

---

### PHASE 8 — Produce Samples, Benchmarks, Costs  *(Day 4, 2:30–8:00, plus overnight render #3)*
1. Produce the final videos (Deliverable 05):
   | Sample | Mode | Target |
   |---|---|---|
   | 01 Arabic nature (fisherman) | hybrid, fisherman via keyframe+I2V | 30–45 s |
   | 02 Arabic historical souk | hybrid, opening disclaimer card ("historically inspired") | 30–45 s |
   | 03 Arabic water cycle | mostly stock + 1 AI clip | 30–60 s |
   | 04 English explorer | hybrid, explorer via I2V, English TTS+subs | ~30 s |
   | 05 Long Arabic text | full storyboard + duration estimate + full narration + **representative 30–45 s segment** | segment |
   | 06 Character consistency | 3× keyframe→I2V | 3 clips + contact sheet |
   Also: a standalone **T2V clip** and a standalone **I2V clip** (mandatory evidence), and a 9:16 and a 1:1 export of Sample 01.
2. **Benchmarks** (`notebooks/02_video_models_bench.ipynb`): the same 3 prompts on every model that runs locally, recording seconds per output second, VRAM peak, resolution and a 1–5 subjective score (quality, prompt adherence, motion). Model name, version, repo, licence, parameters, input, output path, time and limitations go into `MODEL_COMPARISON.md`, following PDF §17.
3. **Commercial comparison:** use the same 3 prompts on free tiers only (no paid sign-ups) where they're available. Otherwise, fill the table from public docs and mark it `[P]`.
4. **Overnight render #3:** re-render any scenes that failed QA.

**✅ Checkpoint C8 — Evidence**
- [x] All six sample outputs exist and are linked in §11
- [x] The benchmark table is filled in with `[M]` values for every tested model (`docs/MODEL_COMPARISON.md` §5.10, `notebooks/02_video_models_bench.ipynb`)
- [x] `timings.json` exists for each sample
- [x] Commit `checkpoint: C8 samples` (4040d18)

---

### PHASE 9 — Reports, Presentation, Demo Rehearsal  *(Day 5)*
1. **`docs/COST_INFRA.md`** (Deliverable 06):
   - **Measured:** per-stage seconds on the RTX 3050 (from `timings.json`) and electricity cost (laptop watts × hours × local tariff).
   - **Formula:** `cost/video = Σ_stage(gpu_seconds × $/gpu_second) × (1 + retry_rate) + storage + licensing + overhead`.
   - **Projections `[P]`:** for 30 s, 1, 3, 5 and 10 min and for 100 and 1,000 videos. Cover 7 approaches (commercial API, self-hosted open-source, self-hosted open-weight, stock-only, I2V-only, hybrid, local+cloud mix), with cloud $/h taken from RunPod, Vast.ai, AWS, GCP and DigitalOcean price pages (**write the date checked**).
   - **GPU tier table:** 8 / 16 / 24 / 48 / 80 GB, showing which models run and the compromises at each tier (quantisation, offload, resolution, frames). The 6 GB row is measured.
   - Infrastructure: Docker deployment outline (one `Dockerfile` description, not built), model caching, queue, GPU monitoring (`nvidia-smi dmon`) and storage.
   - Recommendation: the **hybrid** mode gives the best balance of semantic accuracy, quality, time and cost, backed by the measured numbers.
2. **`docs/REPORT.md`** (Deliverable 01). Every PDF §17 heading, in this order: executive summary, objectives, technologies, open-source models, commercial platforms, Arabic evaluation (from notebook 01), model comparison (link), media retrieval evaluation, I2V, T2V, consistency, audio and subtitles, composition architecture, hardware, API, benchmarks, cost (link), licensing, **limitations**, security (keys in env, input size limits, path sanitising, licence tracking, no PII in logs), architecture, **roadmap** (30/60/90 days: bigger GPU → Wan 14B 720p, LoRA per character, WhisperX word-level karaoke subs, Remotion templates, multi-tenant SaaS), and recommendations.
3. **`docs/PRESENTATION.md`**: about 12 slides answering the 10 questions in PDF Deliverable 07, with one slide per question plus architecture, results and costs.
4. **Demo rehearsal:** with a **new Arabic paragraph** never used before, time a fast-demo run in Gradio end to end. Rehearse twice. Keep a backup screen recording.
5. Final README pass: fill in §11 links and tick every box in §10.

**Done (2026-12-04):** `docs/COST_INFRA.md`, `docs/REPORT.md` and `docs/PRESENTATION.md` written; the cost tables come from `bench/phase9_cost.py`. Rehearsal: an unseen Arabic paragraph (a potter in his workshop), `fast_demo`, run twice through the server's job queue (the same queue and pipeline the Gradio button uses): **15.9 min and 10.6 min** end to end, WER 0.085 / 0.106 (§11). The screen recording is the user's to make.

**✅ Checkpoint C9 — Ready to submit**
- [x] All seven deliverables present (§9 table)
- [x] All mandatory conditions ticked (§10)
- [x] A clean clone plus the README install steps works (re-run Phase 0 steps 3–4 in a fresh folder): `git clone` of e32b29e → fresh `py -3.11` venv → `pip install -r requirements.txt` → torch 2.6.0+cu124, `cuda True`, `engine.pipeline` and `api` import (2026-12-04)
- [x] No keys in git history: `git log -p --all` mentions `api_key` only as variable names and empty `.env.example` placeholders; `.env` was never tracked
- [ ] Tag `v1.0` (user)

---

## 7. Five-Day Schedule at a Glance

| Day | Daytime (focus) | Night (GPU queue) | Checkpoints |
|---|---|---|---|
| 1 | Phase 0 setup → Phase 1 smoke tests, licence research | T2V test renders (S01, S04) | C0, C1 |
| 2 | Phase 2 analysis/storyboard → Phase 3 generation + consistency | AI clips for S01/S04/S06 | C2, C3 |
| 3 | Phase 4 retrieval/router → Phase 5 voice/subs → **Phase 6 end-to-end** | AI clips for S02/S03/S05 | C4, C5, **C6** |
| 4 | Phase 7 API+UI → Phase 8 final samples + benchmarks | QA re-renders | C7, C8 |
| 5 | Phase 9 reports, presentation, demo rehearsal | — | C9 |

**If behind schedule at the end of Day 3:** drop the commercial comparison testing (keep it documentation-only), the 9:16 and 1:1 exports, second-language subtitles and SFX, in that order. **Never drop** anything in §10.

---

## 8. 6 GB VRAM Survival Guide
- Run one heavy model at a time: unload Ollama (`keep_alive:0`) and ComfyUI (`/free`) between stages, and run TTS after visuals.
- ComfyUI: start with `--lowvram` if you get OOM errors. Use fp8 or GGUF weights, put the text encoder (umt5/T5) on CPU, and use tiled VAE decode.
- Wan2.1-1.3B: 832×480, 33 frames first, 49 frames only if the time allows. 720p is out of reach locally (document it).
- Keep the laptop cool: elevated stand, performance fan mode. Thermal throttling distorts the benchmarks, so note the ambient conditions.
- Close the browser and other GPU apps during renders. Watch usage with `nvidia-smi -l 2`.

---

## 9. Deliverables Map (PDF §18)

| # | Deliverable | Where | Phase |
|---|---|---|---|
| 01 | Technical research document | `docs/REPORT.md` | 9 |
| 02 | AI model comparison | `docs/MODEL_COMPARISON.md` + `notebooks/02_*` | 1, 8 |
| 03 | Functional proof of concept | `engine/`, `api.py`, `app.py` | 2–7 |
| 04 | Source code repo (code, notebooks, workflows, config, requirements, prompts, storyboards, install, README) | repo root | all |
| 05 | Video samples (AR nature, AR educational, AR historical, EN cinematic, I2V, consistency) | `outputs/` + links in §11 | 8 |
| 06 | Cost & infrastructure report | `docs/COST_INFRA.md` | 9 |
| 07 | Presentation & live demo | `docs/PRESENTATION.md` + Gradio | 9 |

Evaluation weight focus: Arabic & semantics **20%** (Phase 2 eval, reranker) · open-source independence **20%** (all-local stack) · cinematic quality **15%** (prompt study, hybrid routing) · storyboard **10%** · voice/subs/composition **10%** · consistency, research, cost, code and presentation **5% each**.

---

## 10. Mandatory Conditions Checklist (PDF §19) — must all be ✅ before submission
- [x] Arabic content supported end to end (input → analysis → narration → subtitles): Samples 01, 02, 03, 05 and two unseen texts (C7, C9 rehearsal)
- [x] Generated scenes match the original meaning (Phase 2 eval + SigLIP QA scores): recall 0.979, narration verbatim by construction, QA score per scene in every `storyboard.json`
- [x] Genuine AI-generated video footage included (local T2V and I2V clips): `bench/out/wan21_t2v.mp4`, `bench/out/wan22_i2v.mp4`, plus T2V/I2V scenes in Samples 01–06
- [x] Stock footage clearly distinguished from AI footage (on-screen labels + `source_type` in JSON): corner label on every scene, `source_type` / `provider` / `license` per scene
- [x] At least one video model tested with self-hosted inference (Wan2.1 / LTX on the RTX 3050): Wan 2.1, Wan 2.2, LTX T2V and I2V (`docs/MODEL_COMPARISON.md` §5)
- [x] Not dependent on any commercial video API (none used in the pipeline): commercial platforms are documentation-only `[P]`
- [x] Source code and technical explanations provided: `engine/`, `api.py`, `app.py`, `docs/REPORT.md`, `docs/MODEL_COMPARISON.md`, `docs/COST_INFRA.md`, `docs/SERVER.md`
- [x] The workflow can be explained and reproduced (install steps + CLI + demo rehearsal): §11 Install & Run, clean-clone install checked, two timed rehearsals (§11)

---

## 11. Results & Links *(fill in during Phase 8)*
Videos are in `outputs/` and `bench/out/` (gitignored: large binaries). Every job folder also has `subs.srt/.vtt`, `narration.wav`, `storyboard.json` (sources, licences, QA scores, route reasons) and `timings.json`. Measured 2026-12-03 `[M]`.

| Output | File | Duration | Mode | Notes |
|---|---|---|---|---|
| Sample 01 AR nature | `outputs/01_fisherman_ar/final_16x9.mp4` (+ `final_9x16.mp4`, `final_1x1.mp4`) | 37.1 s | hybrid | 2 stock photos · 3 keyframe→I2V (fisherman) · 1 Wan2.1 T2V · WER 0.10 |
| Sample 02 AR historical | `outputs/02_souk_ar/final_16x9.mp4` | 38.4 s | hybrid | 5 stock · 1 Wan2.1 T2V · "historically inspired" card · WER 0.02 |
| Sample 03 AR educational | `outputs/03_water_cycle_ar/final_16x9.mp4` | 38.2 s | hybrid | 2 stock · 2 Wan2.1 T2V · 2 SDXL Ken Burns (S03 regenerated with a clearer prompt) · WER 0.08 |
| Sample 04 EN cinematic | `outputs/04_explorer_en/final_16x9.mp4` | 30.0 s | hybrid, `target_s` 30 | 2 stock · 2 keyframe→I2V (explorer) · English Piper + subtitles · WER 0.00 |
| Sample 05 long AR | full narration `outputs/05_honeybees_ar/narration.wav` + `subs.srt`; segment `outputs/05_honeybees_ar_segment/final_16x9.mp4` | full 234.1 s (estimate 246.4 s) · segment 36.6 s | hybrid | 33-scene storyboard; segment = scenes 1–5: 3 stock · 2 Wan2.1 T2V · WER 0.055 (full) / 0.00 (segment) |
| Sample 06 consistency | `outputs/06_character_en/final_16x9.mp4` · `docs/img/consistency_06.jpg` | 26.5 s | hybrid | 3 keyframe→I2V of Salem (house → lane → garden) · 1 Wan2.1 T2V closing shot · card · WER 0.01 |
| Standalone T2V | `bench/out/wan21_t2v.mp4` (+ `bench_p2/p3_wan21_t2v.mp4`) | 2.1 s | Wan2.1 T2V 1.3B | 832×480, 33 frames, 453 s on the RTX 3050 |
| Standalone I2V | `bench/out/wan22_i2v.mp4` (+ `bench_p2/p3_wan22_i2v.mp4`) | 1.4–2.0 s | Wan2.2 TI2V 5B Q4 | from the SDXL frame `bench/out/sdxl/smoke_sdxl_00001_.png` |
| C9 rehearsal ×2 (unseen AR) | `outputs/c9_rehearsal1_potter_ar/final_16x9.mp4`, `outputs/c9_rehearsal2_potter_ar/final_16x9.mp4` | 42.2 s / 39.6 s | fast_demo | **15.9 / 10.6 min** end to end (cold vs warm caches) · 6+1 and 5+1 stills+stock · same potter in every scene · WER 0.085 / 0.106 |
| Chinese (multilingual) | `outputs/07_lantern_zh/final_16x9.mp4` | 30.0 s | fast_demo | Chatterbox zh voice, CJK subtitles with kinsoku line breaks |
| Hindi finance text (stress test) | `outputs/08_homeloan_hi/final_16x9.mp4` | 106.3 s | hybrid | 19 scenes, 63 min; abstract advice → 0 stock hits, 17 stills + 2 T2V, a "presenter" that changes per scene (REPORT §19) · WER 0.24 |

QA flags (SigLIP below threshold) that remain: 01 S02 (I2V drift at the end) and S06; 03 S01/S02/S03/S05; 04 S02; 05-segment S03; 06 S02/S03. Checked by eye: all but 01 S02 show their scene; `qa_threshold_ai` 0.10 is strict for landscapes (README §12, MODEL_COMPARISON §5.10).

### Install & Run
Prerequisites (Phase 0): NVIDIA driver, Python 3.11, FFmpeg full build (gyan.dev: libass, xfade, zoompan, sidechaincompress, loudnorm), Ollama, Git Bash. About 40 GB of disk for model weights.
```powershell
# 1. Engine
git clone <repo>; cd grids-ai-cinematic-engine
py -3.11 -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt          # torch 2.6 cu124 + chatterbox, piper, faster-whisper, fastapi, gradio
copy .env.example .env                   # optional: PEXELS_API_KEY, PIXABAY_API_KEY (keyless Commons/Openverse otherwise)
ollama pull qwen3:8b

# 2. ComfyUI in its own venv, next to this repo (../ComfyUI), with the two custom nodes the workflows use
git clone https://github.com/comfyanonymous/ComfyUI ..\ComfyUI
git clone https://github.com/city96/ComfyUI-GGUF ..\ComfyUI\custom_nodes\ComfyUI-GGUF
git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus ..\ComfyUI\custom_nodes\ComfyUI_IPAdapter_plus
#    (tested commits: ComfyUI 77a66bf, GGUF 6ea2651, IPAdapter a0f451a; see deploy/comfyui.Dockerfile)
#    install ComfyUI's requirements.txt + ComfyUI-GGUF's into that venv, then start it: python main.py  (http://127.0.0.1:8188)
bash setup_models.sh                     # Git Bash: ~33 GB of weights into ../ComfyUI/models, resumable
bash setup_models.sh fonts               # CJK subtitle font (only for zh / ja / ko)

# 3. Run
python app.py          # UI http://127.0.0.1:8000/ui + API http://127.0.0.1:8000/docs (one process, one GPU queue)
python -m engine.pipeline samples/inputs/01_fisherman_ar.txt   # CLI (resumes a job; --fresh, --mode, --language, --export 9:16 1:1)
python -m engine.pipeline --regenerate 01_fisherman_ar S04     # redo one scene (--prompt, --source, --narration)
uvicorn api:app --port 8000                                    # API only
```
Linux server with Docker: [docs/SERVER.md](docs/SERVER.md). Self-checks: `python bench/test_router.py`, `python bench/test_generate.py`, `python bench/test_languages.py`.

---

## 12. Decisions Log *(append-only; every deviation from this plan goes here)*
| Date | Decision | Reason | Phase |
|---|---|---|---|
| 2026-11-30 | Local-only on RTX 3050 6 GB, 5-day plan | User constraint | — |
| 2026-11-30 | ComfyUI as the local diffusion server; Ollama for the LLM | Best low-VRAM handling; swapping models needs no code changes | — |
| 2026-11-30 | ComfyUI installed via `git clone` + its own `uv` venv (Python 3.12, torch 2.11 cu128) at `../ComfyUI`, not the portable build | Scriptable and reproducible; same result | 0 |
| 2026-11-30 | Project venv is Python 3.11 + torch 2.6.0 cu124, **separate** from ComfyUI's | `chatterbox-tts 0.1.7` pins torch 2.6 / transformers 5.2 / gradio 6.8 | 0 |
| 2026-11-30 | Added `setup_models.sh` (resumable weight downloads) and `bench/` (smoke tests) to the repo | Reproducibility; deliverable 04 asks for install instructions and generation scripts | 0 |
| 2026-11-30 | Downloads run as one sequential priority queue (T2V → I2V → SDXL → LLM → LTX → IP-Adapter) | The link saturates; parallel downloads delayed the critical path | 0 |
| 2026-11-30 | ComfyUI workflows save PNG frames; `engine/generate.py` muxes them to MP4 with FFmpeg | `SaveVideo` takes a nested dynamic-combo input that's fragile in API format; frames also give the last frame for I2V chaining | 1 |
| 2026-11-30 | LTX-Video / LTX-2 is **benchmark-only**, never a production dependency | LTX licence forbids use in a product competing with Lightricks; Grids plans a video SaaS | 1 |
| 2026-11-30 | **T2V: Wan 2.1 T2V-1.3B** (832×480, 30 steps; ~219 s per output-second, 5.5 GB peak) | Best semantic adherence that fits 6 GB; Apache-2.0. LTX is 12× faster but showed weak semantics and has a restrictive licence | 1 |
| 2026-11-30 | **I2V: Wan 2.2 TI2V-5B GGUF Q4_K_M** (~181 s per output-second, 5.9 GB peak). LTX 2B I2V allowed for internal previews only | Identity preserved, Apache-2.0 | 1 |
| 2026-11-30 | **TTS: Piper for AR (`ar_JO-kareem-medium`) and EN (`en_US-lessac-medium`)**; Chatterbox demoted to WER-gated expressive mode | Measured Whisper WER: Piper AR 0.059 vs Chatterbox AR 0.12–0.41; Piper EN 0.0 vs 0.18. Runs on CPU, leaving VRAM free. **Plan deviation** from §3 | 1 |
| 2026-11-30 | **LLM: `qwen3:8b`** (Q4_K_M, `think:false`) | Fluent Arabic, 12.6 tok/s; ALLaM-7B compared in Phase 2 | 1 |
| 2026-11-30 | Never send Arabic through shell `curl`; call Ollama/ComfyUI from Python | Git Bash on Windows mangled the UTF-8 Arabic in `curl -d` | 1 |
| 2026-11-30 | Claude doesn't commit; the user commits each checkpoint | User instruction (rule 9 updated) | — |
| 2026-11-30 | **Storyboard design: the LLM never writes narration.** Code splits the text into clauses; the LLM groups clause ids into scenes; a validator enforces that every clause is used once, in order, and retries with the error fed back | Guarantees narration and subtitles are the original Arabic verbatim, so no meaning is lost in paraphrase (PDF §7.1 "original Arabic meaning must be preserved") | 2 |
| 2026-11-30 | Silent shots (no narration) are allowed only as the first or last scene | Establishing/closing shots are normal film grammar; a silent shot mid-narration breaks the voiceover | 2 |
| 2026-11-30 | Character appearance is appended by **code** (`role: bible`) to every prompt where the character appears; the LLM refers to characters by role only | Identical description text in every prompt is the cheapest consistency lever; LLM paraphrasing drifted | 2 |
| 2026-11-30 | Scene durations are estimated from measured Piper speech rates (AR 1.33, EN 2.96 words/s) and stretched to `target_s`; Phase 5 replaces them with real TTS lengths | Sample 04 has only ~12 s of narration, but the PDF expects ~30 s | 2 |
| 2026-11-30 | Added `bench/eval_llm.py`: field-level element recall per sample, plus verbatim, order and bible checks; the notebook reads its output | Reproducible Arabic evaluation (PDF §10.2: "actual Arabic text, not benchmarks") | 2 |
| 2026-11-30 | System-prompt examples must **never** come from the test samples (now baker / lantern / goats) | Examples like "fisherman, nets, wooden boat" leaked into outputs (e.g. Sample 06 got id `fisherman`) and would inflate scores that the unseen live-demo text can't match | 2 |
| 2026-11-30 | Validators added: analysis values must be English (no Arabic script outside `name_original`); at least 75% of the target narrated scenes; character references resolved by id, role or name in code | Qwen3 once wrote the whole Sample 02 analysis in Arabic; a strict scene count cost 3 retries (~8 min); scenes said "Salem" while the id was different, so the bible was skipped | 2 |
| 2026-11-30 | Scene count comes from screen time (`words ÷ measured speech rate`, or the target duration) at about 6 s per scene, not from word count | English is read about 2× faster than Arabic, so word-based counts gave 2.4 s English scenes | 2 |
| 2026-11-30 | Ollama `num_ctx` 6144 (not 8192) + one retry on HTTP 500 | 8192 put qwen3:8b at 6.6 GB (37% CPU) and triggered a CUDA OOM on reload; the longest call is ~4.5k tokens | 2 |
| 2026-11-30 | Sample 06 input rewritten from a character sheet into narrative prose | The sheet format produced close-ups of eyes and feet instead of the three PDF scenes (house → lane → garden) | 2 |
| 2026-12-01 | IP-Adapter Plus runs at **weight 0.6, start_at 0.2** (not 0.6–0.8 from step 0) | Measured sweep: from step 0 every keyframe copied the reference photo itself (grey studio, same pose) and lost the scene; 0.7/0.3 left a semi-transparent "ghost" body; 0.6/0.2 kept scene + identity | 3 |
| 2026-12-01 | Best-of-4 reference is picked by SigLIP vs the bible; a hand-picked `outputs/<job>/char_<id>.png` overrides it | SigLIP-base scored a thobe and a shirt+shorts almost equal (0.183 vs 0.182): fine attributes are beyond it, so a human override is kept | 3 |
| 2026-12-01 | Every negative prompt = the LLM's scene negative + generic artifact list + anti-cartoon terms for realism styles | The LLM's negatives ("modern objects, plastic…") never exclude illustration; SDXL rendered Sample 06 as a cartoon even without IP-Adapter | 3 |
| 2026-12-01 | I2V chaining: `auto` chains a scene from the previous clip's last frame only when it directly follows with the same location and cast; `all` = README fallback | Different locations (house → lane → garden) need a new keyframe; same-place continuations need continuity | 3 |
| 2026-12-01 | Overnight render #2 = all recurring-character scenes of Samples 01, 04, 06 (keyframe→I2V), rendered in the daytime (~55 min of GPU) | The router isn't built, but its rule 1 already sends these scenes to `ai_image_i2v`; non-character scenes wait for the Phase 4 stock score | 3 |
| 2026-12-01 | Phase 4 QA must SigLIP-score the **first, middle and last** frames of AI clips (not just one) | Sample 01 S02 drifted off the subject only at the end of the clip (last-frame score 0.089 vs ≥0.124 earlier) | 3 |
| 2026-12-01 | `engine/retrieve.py` started in Phase 3 with the SigLIP scorer only; `sentencepiece` added to requirements | Needed for the best-of-4 pick and QA; transformers 5 won't load the SigLIP tokenizer without sentencepiece | 3 |
| 2026-12-01 | **Stock providers: Wikimedia Commons (video) + Openverse (photos), keyless.** Pexels/Pixabay code kept and auto-enabled by keys in `.env` | Pexels has paused new API keys; Pixabay's key page was rate-limited. README §3 lists both as fallbacks. **Plan deviation** | 4 |
| 2026-12-01 | CC BY-SA stock allowed by default, flagged per asset; `allow_share_alike: false` drops it | Most Commons video is BY-SA; ShareAlike would make the final video BY-SA, which a commercial product may not want | 4 |
| 2026-12-01 | **`rerank_threshold` 0.04** (not 0.10); scene text stays description + full prompt | 20 hand-labelled pairs: AUC 0.75 (best of 4 text formulations); 0.04 = 0.90 accuracy with 0 wrong accepts; 0.10 rejected everything (`notebooks/04`) | 4 |
| 2026-12-01 | Separate `qa_threshold_ai` 0.10 for AI visuals; stock QA uses 0.04 | AI visuals are scored against their own prompt and run higher; 0.04 would pass the drifted I2V clip (0.088) | 4 |
| 2026-12-01 | Zero-shot SigLIP **not-footage filter** (game capture / map / satellite / chart / slide vs real photo) | Free libraries return 0 A.D. gameplay (0.072 for "ancient Arab city") and NASA visualisations that outscore real photos; the filter dropped ~25% of candidates and none of the labelled relevant ones | 4 |
| 2026-12-01 | Two-pass rerank (one frame for all, extra frames for the top 6 videos); a host that keeps answering 429 is skipped for the rest of the run | Keeps request bursts small; `upload.wikimedia.org` throttles bursts | 4 |
| 2026-12-01 | HTTP User-Agent carries a contact URL (the project repo; `HTTP_USER_AGENT` in `.env` overrides) | Wikimedia UA policy: the anonymous UA got HTTP 429 on every media file; the same file with the contact UA got 200 (A/B tested) | 4 |
| 2026-12-01 | **Stock picks are QA'd on the downloaded file**; on failure the router tries the next candidate (≤3 tries), then falls back to AI | Thumbnail scores flattered wrong clips: a frozen drop and a 1951 newsreel passed rerank, then scored 0.009/0.004 on their real frames | 4 |
| 2026-12-01 | Not-footage **title blocklist** (gameplay, simulation, visualization, animation, render, screenshot, infographic, diagram) on top of the SigLIP check | SigLIP rated a top-down 0 A.D. game capture as a real photo, and it was picked for Sample 02 S06 | 4 |
| 2026-12-01 | Assets already used in the job are **excluded** (not just penalised); a passing video beats a better-scoring photo; aspect band 1.25–2.4 for 16:9 | No repeats guaranteed; motion is more cinematic; Openverse "wide" returned 5:1 panoramas that would be cropped away | 4 |
| 2026-12-01 | "Recurring character" = appears in 2+ scenes; `max_ai_clips` counts T2V clips only | Single-appearance characters can come from stock. Open issue: Sample 05's worker bee recurs in ~30 scenes, so all of them would go to I2V; revisit in Phase 8 | 4 |
| 2026-12-02 | Phase 5 narration = **Piper with its built-in tashkeel on**; Chatterbox expressive mode not built | No diacritics: WER 0.37–0.43; Piper's libtashkeel: 0.00–0.10, as good as hand tashkeel (§5.9). Chatterbox lost the Phase 1 WER test | 5 |
| 2026-12-02 | Timeline contract: scene k starts at the sum of the earlier `duration_s`; narration starts 0.2 s in; narrated scene = max(audio + 0.4 s, `--min-scene`, default 5 s). Phase 6 must keep total length = sum of durations (pad clips by the xfade overlap) | Subtitles and `narration.wav` are timed to this; compose must not shift it | 5 |
| 2026-12-02 | WER/Whisper helpers moved from `bench/smoke.py` to `engine/voice.py`; `num2words` added for digits → words | The engine needs the QA; one copy | 5 |
| 2026-12-02 | Subtitle font Noto Naskh Arabic (OFL, `assets/fonts/`) at size 52; English uses Arial | libass loads it via `fontsdir`; 40 px read too small | 5 |
| 2026-12-03 | Client clarifications: "animated video" = **moving video** (not a cartoon style); HeyGen and Jogg are **reference only** (no avatar or lip-sync feature); scenes stay **phrase-level** with subtitles timed to the spoken words | Client feedback after reviewing Pictory / HeyGen / Jogg | 6 |
| 2026-12-03 | **Word-timed subtitles:** cue boundaries inside a scene sit in the pause between the real spoken words (faster-whisper `word_timestamps`, taken from the existing WER pass → `words.json`); character-count split stays as the fallback. Cues are balanced before line-wrapping | The client's main ask is voice ↔ subtitle ↔ scene sync. No extra model and no extra pass; it also removed one-word orphan cues | 6 |
| 2026-12-03 | Music bed: Komiku "Balance" (**CC0**, Wikimedia Commons / FMA, `assets/music/LICENSE.txt`), volume 0.25, `sidechaincompress` under the narration, `loudnorm` −16 LUFS | First CC0 instrumental found that fits a calm documentary tone; swap it in `config.yaml` | 6 |
| 2026-12-03 | AI/stock corner labels are burned in through the **same ASS file** as the subtitles (a `Label` style), not `drawtext`; the soft track in the MP4 is the SRT | One libass pass, no Windows font-path escaping for `drawtext` | 6 |
| 2026-12-03 | Compose pads every clip but the last by its transition length (0.5 s xfade; `cut` = 1 frame), so xfade offset k = start of scene k and the video length = Σ `duration_s` = narration length | Keeps the Phase 5 timeline contract: voice, subtitles and pictures can't drift apart | 6 |
| 2026-12-03 | 9:16 / 1:1 exports (`--export`) are **centre crops** of the scenes; for a real vertical or square video, run the pipeline with `--aspect 9:16` so SDXL and Wan render in that shape | Measured: the 1:1 crop of Sample 01 S02 cuts the fisherman out of frame. Smart (subject-aware) cropping → Parking Lot | 6 |
| 2026-12-03 | Wan2.1 S06 (birds over a golden sea) scores SigLIP 0.0905 < `qa_threshold_ai` 0.10, yet matches the text by eye; it is kept and flagged, not auto-re-rendered. A regenerated stock S04 (0.064, passed) was a dark night shot, worse than the original golden one | SigLIP-base misses colour and time-of-day details; the threshold flags scenes for human review, it doesn't decide alone. Revisit with the Phase 8 benchmarks | 6 |
| 2026-12-03 | **API + UI in one process:** `api.py` owns a single worker thread (`queue.Queue`, FIFO) for every GPU task; the Gradio UI is mounted on the same FastAPI app at `/ui` and submits to that queue. Long runs return a job id (poll `GET /jobs/{id}`: status, stage, progress %); single steps wait for their turn and answer, or return a task id with `?wait=false` | One GPU: a second process (UI next to API) would race it for VRAM. README §2 asked for one in-process worker | 7 |
| 2026-12-03 | **`fast_demo` mode** for the live test: hybrid with no T2V, and recurring-character scenes get an SDXL + IP-Adapter keyframe from the character reference + Ken Burns instead of I2V | I2V costs ~4.5 min per scene, T2V ~10 min: the < 10 min demo budget only fits stills. The keyframe still keeps identity | 7 |
| 2026-12-03 | **Compose bug fixed:** clips get 2 spare frames (rounded up), and compose now fails if the video stream is shorter than the timeline | Measured on the C7 run: a clip rounded *down* to whole frames ended before its 1-frame "cut" xfade, and ffmpeg silently ended the picture at 10 s under 35.5 s of audio, with no error | 7 |
| 2026-12-03 | fast_demo quality, measured on unseen text (Layla in a palm grove): 556 s end-to-end, WER 0.068; identity held in all 4 character scenes. Limits: IP-Adapter keyframes still lean towards the reference's studio look (one failed QA at 0.047; regenerating it from the UI gave 0.126 in 61 s), and one stock pick was culturally wrong (saguaro cacti for an Arab oasis) | SigLIP scores the scene, not its culture or region; the per-scene regenerate button is the recovery path in the demo | 7 |
| 2026-12-03 | **I2V budget** `max_i2v_scenes: 8` (like `max_ai_clips`): beyond it, character scenes get a reference keyframe + Ken Burns; `fast_demo` = both budgets at 0 | Unbounded, the hybrid router would spend ~2.5 h of I2V on a 33-scene film. Closes the Phase 4 open issue | 8 |
| 2026-12-03 | **No identity lock in educational / documentary texts:** their recurring subjects (Sample 05's worker bee) are routed like any scene (stock → T2V → Ken Burns) | Measured: locking the bee gave four near-identical "bee on a ledge" shots (IP-Adapter reference + last-frame chaining), with no hive, grove or flight; 3 of 4 failed QA. Any real bee is the right bee in an educational film | 8 |
| 2026-12-03 | "Historically inspired" disclaimer card (`config.yaml` `disclaimer`) burned in for the first 4.5 s whenever the analysis says `content_type: historical` (Samples 02, 06) | PDF: speculative historical visuals must be labelled; a top-centre overlay keeps the narration timeline unchanged | 8 |
| 2026-12-03 | Benchmark = Phase 1's fisherman prompt + 2 new prompts (souk, rain on a river) with identical settings; subjective 1–5 scores come from first/middle/last-frame contact sheets and are marked as one reviewer's judgement | Reuses 25 min of measured Phase 1 runs; frames are reviewable, motion is only partly visible in stills | 8 |
| 2026-12-03 | `Storyboard.target_s` stored, and the voice stage spreads it across the narrated scenes (the same rule as the storyboard) | Sample 04's ~12 s of English narration came out at 19 s: voice reset every scene to 5 s and lost the requested 30 s. Now 30.0 s | 8 |
| 2026-12-03 | Scenes with **two or more** recurring characters skip IP-Adapter (plain SDXL with every bible in the prompt); one character keeps its reference keyframe | User test (girl + grandfather): one reference applied to the whole frame turned the grandfather into a second copy of the girl. After the fix both people appear, but SDXL swaps clothing between them (the yellow raincoat went to the grandfather). Proper fix = regional IP-Adapter (one reference per masked region), roadmap | 8 |
| 2026-12-03 | Commercial platforms stay documentation-only `[P]` | README Phase 8 step 3 allows that without free-tier sign-ups; none were made | 8 |
| 2026-12-03 | No language picker in the UI or API: the language is detected from the text (Arabic share of letters), as the CLI already does | A picker could contradict the text; detection was right on all six samples | 7 |
| 2026-12-03 | API safety: text ≤ 20,000 chars; job ids `[A-Za-z0-9_-]{1,64}`; downloads resolved and kept inside the job folder; I2V uploads re-encoded through PIL | README Phase 9 security list (input size, path sanitising) | 7 |
| 2026-12-04 | **10 languages** (ar, en, he, ur, es, pt, nl, zh, ja, ko; Hindi added the same day → 11) from one `config.yaml` `languages` table (voice, font, RTL, ISO 639-2, words/s, disclaimer); adding a language = one row. Detection by script (Hangul / kana / Han / Hebrew / Urdu-only letters / Arabic), Latin languages by a stopword vote; API, UI and CLI take an optional `language` override. **Replaces the 2026-12-03 "no language picker" decision** | Client feedback (Dec 4): server use in Arabic, Hebrew, Spanish, Dutch, Portuguese, Urdu, Chinese, Korean, Japanese, English "and any other language". With four Latin-script languages, detection alone can't be trusted on short texts | 9 |
| 2026-12-04 | Voices: Piper for ar, en, he, ur, es, pt, nl (nl_NL-**pim**: WER 0.05 vs mls 0.38, which dropped a sentence); **Chatterbox Multilingual (MIT) for zh, ja, ko**, at temperature 0.5 with a runaway check (take > 2.5× expected length → next seed) | Piper's ja/ko voices are CC BY-NC-SA and its zh dataset licence is unknown (repo gone). Chatterbox zh at the default temperature 0.8 added ~20 s of babble after a 4 s line; at 0.5: WER 0.03. Chatterbox he scored 0.89, so Hebrew stays on Piper. Measured table: docs/SERVER.md §5 (`bench/languages_av.py`) | 9 |
| 2026-12-04 | WER tokens: Chinese, Japanese and Korean are scored per character (CER); Whisper gets a Simplified-Chinese prompt. `num2words` is skipped for languages it lacks (zh, ur) | Space-split WER is 1.0 for any unspaced sentence; Korean spacing varies ("밀어 넣었다"); Whisper wrote Traditional characters for Mandarin audio. The missing num2words converter raised inside `wave.open`, which masked it as "# channels not specified" | 9 |
| 2026-12-04 | Subtitles: RLM for every `rtl` language; zh/ja break after punctuation (，。、…) when the lines fit, else balanced at any character, and a line never starts with closing punctuation (kinsoku); zh/ja/ko lines hold 40% of the characters (≈16 per line at 16:9). Fonts: Noto Sans (Latin, labels), Noto Sans Hebrew, Noto Naskh Arabic (also **Urdu**), Noto Sans CJK (19 MB, `setup_models.sh fonts`, not in git) | Arial isn't on a Linux server. Noto Nastaliq Urdu rendered tiny and broken in libass; Naskh is readable. Checked on burned frames for all 10 languages. The first Chinese video showed a line starting with "，" | 9 |
| 2026-12-04 | **Hindi** (`hi`): Piper hi_IN-**rohan** (IndicTTS, CC BY 4.0 + IIT Madras EULA), Noto Sans Devanagari, Devanagari detection, "।" / "॥" as clause ends. WER tokens now drop punctuation by Unicode category instead of `[^\w]` | User request. Measured WER 0.21–0.29 vs Chatterbox hi 0.50 (mispronounced नाव, समुद्र); Piper pratham / priyamvada are CC BY-NC-SA. Devanagari vowel signs (ि ं) aren't `\w`, so the old tokenizer cut every Hindi word into pieces | 9 |
| 2026-12-04 | A subtitle cue never spans a sentence end (. ! ? ؟ ۔ । 。 ！ ？); within a sentence cues stay balanced as before | Hindi check: a cue ended at "धकेल" and the next began "दिया।". Same cue count and timing on all six samples (their scenes are single sentences) | 9 |
| 2026-12-04 | Analysis gets the **source language** ("Source language: Chinese") and the bible rule now says: the image model sees only the bible, so it names the ethnicity/region and regional clothing; with no place in the text, people follow the source language's culture | First Chinese video (red lantern, stone bridge, tea house): the boatman's bible was "old man … simple clothing, worn hat" and SDXL drew a Western man in a cowboy hat; `name_original` came back in Arabic. After: "old Chinese man … traditional dark blue cotton jacket, bamboo hat", "老船夫"; Sample 01 → "Arab man … linen shirt", Sample 06 Salem in a thobe | 9 |
| 2026-12-04 | **Server deployment:** `API_KEY` → `X-API-Key` on every route, and the UI login; `HOST`/`PORT` env; `app.py` refuses a non-local bind without a key. `Dockerfile` (engine) + `deploy/comfyui.Dockerfile` (pinned ComfyUI + GGUF + IPAdapter commits) + `docker-compose.yml` (engine, Ollama, ComfyUI on one GPU; only the engine is published). Guide: `docs/SERVER.md` | Client asked how to run it on their own server, fully under their control. Everything already talks over HTTP, so the three servers become three containers without code changes. Docker files not built yet (no Docker on the dev laptop) | 9 |
| 2026-12-03 | `Scene.seed` added: regenerating an AI scene bumps it (same prompt + same seed = the same picture); regenerating a stock scene re-ranks with its current pick and every other scene's excluded | Scene-level regeneration has to produce something different without touching other scenes | 6 |
| 2026-12-04 | Cost projections come from one small model (`bench/phase9_cost.py`): measured unit costs per scene × scene count (6 s per scene), 50% stock misses, 30% character scenes, the hybrid T2V/I2V caps, 5% retries. It asserts it lands inside the measured hybrid (17–32 min) and fast_demo (8–11 min) ranges. Cloud = laptop seconds ÷ an assumed speed-up (4090/L40S 4.5×, from Wan's published 4090 time) × $/h checked 2026-12-04 | No cloud GPU was rented; one transparent, reproducible model beats hand-filled tables. Every cloud figure is `[P]` | 9 |
| 2026-12-04 | Demo rehearsal driven through `POST /jobs` on the running server, not by clicking the UI | The Gradio button submits the same job to the same queue and pipeline (C7 proved the UI path); a script can time it exactly and log GPU power. The screen recording stays with the user | 9 |
| 2026-12-04 | REPORT.md follows the §17 heading list written in this README (Phase 9 step 2); PRESENTATION.md has one slide per likely Deliverable 07 question | The PDF brief isn't in the repo; the README list is the copy of record. Check the 10 slide questions against the PDF before presenting | 9 |
| 2026-12-04 | Rehearsal findings, kept as known limits: the LLM read «أخواتها» (the jar's "sisters" = the other jars) as a character, and labelled a timeless potter story `historical`, so the disclaimer card showed; the opening aerial was European farmland | Idioms and period are beyond a literal analysis prompt; the per-scene regenerate covers the shot, and the disclaimer is harmless | 9 |

## 13. Parking Lot *(ideas that come up mid-project; not done unless promoted to §12)*
- WhisperX word-level karaoke subtitles
- LoRA per recurring character
- Remotion templates for titles
- RIFE frame interpolation for smoother stretched clips
- Subject-aware cropping for the 9:16 / 1:1 exports (keep the character in frame)
- Docker image build test on a Linux GPU server (files written 2026-12-04, not built yet)
- Second-language subtitles (e.g. Arabic narration + English subtitles) via LLM translation of the cues
