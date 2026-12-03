# Deliverable 02 — AI Model Comparison

**Last research pass:** 2026-11-30 · **Test machine:** Acer Nitro V, i5-13th gen, RTX 3050 Laptop **6 GB VRAM**, 16 GB RAM, Windows 11, NVIDIA driver 581.57 (CUDA 13.0)
**Tags:** `[M]` measured on the test machine · `[P]` from official docs, model cards or secondary sources (not verified here) · `[2°]` secondary source only (blog), treat with caution.

Licences were read from Hugging Face model-card metadata on 2026-11-30 unless stated.

---

## 1. Open-source vs open-weight: the distinction the PDF asks for

| Class | Meaning | Examples |
|---|---|---|
| **Open source (OSI licence on code and weights)** | Apache-2.0 / MIT: commercial use, modification and SaaS allowed. Only attribution and patent terms apply. | Wan 2.1/2.2, CogVideoX-**2B**, Mochi 1, Open-Sora 2.0, AnimateDiff (code), FLUX.1-**schnell**, Qwen3, Chatterbox, Piper voices repo, faster-whisper, SigLIP |
| **Open weight, restricted** | Weights downloadable, but the licence adds field-of-use, revenue, territory or competition limits | HunyuanVideo / 1.5 (Tencent Hunyuan Community: excludes EU/UK/South Korea, MAU cap), LTX-Video / LTX-2.x (free under $10M revenue, **and no use in a product that competes with Lightricks**), CogVideoX-**5B** (CogVideoX licence), SVD (Stability Community: free under $1M revenue), SkyReels V2/V3 (Skywork licence), SD 3.5 (Stability Community) |
| **Non-commercial** | Research or evaluation only | FLUX.1-dev, XTTS-v2 (Coqui Public Model Licence), Meta MMS-TTS (CC-BY-NC-4.0) |

> **Implication for Grids Apps.** The long-term goal is a video-generation **SaaS**. The LTX-2.x licence prohibits use in a product competing with Lightricks (who sell LTX Studio), so LTX is **benchmark/fallback only**. The production default must be Apache/MIT: **Wan 2.x**.

---

## 2. Video generation models (PDF §10.1)

| Model (version) | Arch / params | Licence | T2V | I2V | Native res / length | VRAM (official → community low-VRAM) | Speed (ref.) | Fine-tune | Fits 6 GB? |
|---|---|---|---|---|---|---|---|---|---|
| **Wan 2.1 T2V-1.3B** | DiT + umT5 + Wan-VAE, 1.3B | Apache-2.0 | ✅ | ❌ (VACE/Fun variants) | 832×480, 81 f @16 fps (5 s) | 8.19 GB official with offload `[P]` | ~4 min / 5 s on RTX 4090 `[P]` | LoRA (DiffSynth, musubi) | **Yes, with offload** → see §5 |
| Wan 2.1 T2V/I2V-14B | DiT, 14B | Apache-2.0 | ✅ | ✅ | 480p/720p, 81 f | ≥24 GB fp8+offload; 80 GB bf16 `[P]` | slow | LoRA | ❌ |
| **Wan 2.2 TI2V-5B** | DiT + high-compression VAE (16×16×4), 5B | Apache-2.0 | ✅ | ✅ | 1280×704, 24 fps | 24 GB official; **8 GB** ComfyUI offload `[P]`; GGUF Q4 ≈ 3.4 GB file | < 9 min / 5 s 720p on 4090 `[P]` | LoRA | **Candidate (GGUF Q4)** → §5 |
| Wan 2.2 T2V/I2V-A14B | MoE 27B (14B active) | Apache-2.0 | ✅ | ✅ | 480p/720p | 80 GB official; 24 GB fp8 ComfyUI `[P]` | — | LoRA | ❌ |
| HunyuanVideo (v1) | DiT, 13B | Tencent Hunyuan Community | ✅ | ✅ (I2V repo) | 720p, 129 f | 45 GB (544p) / 60 GB (720p) `[P]` | ~6 min / 5 s on 4090 (quantised) `[2°]` | LoRA | ❌ |
| HunyuanVideo 1.5 | DiT, 8.3B | Tencent Hunyuan Community | ✅ | ✅ | 480p/720p, SR to 1080p | 14 GB with offload `[2°]` | < 75 s @480p (high-end) `[2°]` | LoRA | ❌ |
| FramePack | Next-frame packing on HunyuanVideo weights | code Apache-2.0, **weights Tencent** | ❌ | ✅ | long I2V (minutes) | **6 GB** `[2°]` | slow but constant memory | — | Yes, but licence-restricted |
| **LTX-Video 0.9.8 2B distilled** | DiT, 2B (fp8 file 4.46 GB) | LTXV Open Weights (≤ $10M revenue, non-compete) | ✅ | ✅ | 768×512+, 24–30 fps | 12 GB recommended; runs lower in ComfyUI `[P]` | ~90 s / 5 s on 4090 `[2°]` | LoRA | **Fallback candidate** |
| LTX-2 / 2.3 / 2.5 | DiT 19–22B, audio+video | LTX-2.x Community (same limits) | ✅ | ✅ | up to 4K (upscaled), 50 fps | 32 GB; GGUF Q3 ≈ 12 GB `[2°]` | — | LoRA | ❌ |
| CogVideoX-2B | 3D DiT, 2B | Apache-2.0 | ✅ | ❌ | 720×480, 49 f @8 fps (6 s) | **~4 GB** diffusers sequential offload `[P]` | very slow with offload | LoRA / full | Yes (slow, low quality) |
| CogVideoX-5B / 5B-I2V / 1.5-5B | 3D DiT, 5B | CogVideoX licence (restricted) | ✅ | ✅ | 720×480; 1.5: 1360×768, 10 s | 5 GB minimum with offload `[P]` | very slow | LoRA | Technically, too slow |
| Mochi 1 (preview) | AsymmDiT, 10B | Apache-2.0 | ✅ | ❌ | 848×480, 5.4 s @30 fps | ~60 GB official; ~20 GB ComfyUI `[P]` | ~8 min / 5 s on 4090 `[2°]` | LoRA trainer | ❌ |
| Stable Video Diffusion XT | UNet video, 1.5B | Stability Community (≤ $1M revenue) | ❌ | ✅ | 1024×576, 25 f | ~10 GB; lower with offload + `decode_chunk_size` `[P]` | — | — | Possible (fallback) |
| SkyReels V1 | HunyuanVideo fine-tune (human-centric) | tagged Apache-2.0 but **derived from Hunyuan** → Tencent terms apply | ✅ | ✅ | 544p, 97 f | ≥24 GB `[P]` | — | — | ❌ |
| SkyReels V2 / V3 | Wan-based, 1.3B–14B, diffusion-forcing (infinite length) | Skywork licence | ✅ | ✅ | 540p/720p, long video | 1.3B ~ 15 GB `[P]` | — | — | ❌ |
| AnimateDiff | SD1.5 + motion module | Apache-2.0 (code) + SD1.5 OpenRAIL-M | ✅ (via SD) | ✅ (img2vid variants) | 512×512, 16 f | 6–8 GB `[P]` | fast | motion LoRA | Yes (dated quality) |
| Open-Sora 2.0 | DiT, 11B | Apache-2.0 | ✅ | ✅ | 256p / 768p | multi-GPU for 768p `[P]` | — | full | ❌ |
| Kandinsky 6.0 Lite (2026) | 3B | MIT | ✅ | ? | — | 12 GB `[2°]` | — | — | ❌ |

**Shortlist for this laptop (smoke-tested in §5):** Wan 2.1 T2V-1.3B (T2V, primary) · Wan 2.2 TI2V-5B GGUF Q4 (I2V, primary) · LTX-Video 2B distilled fp8 (fallback/benchmark only, licence) · SVD-XT (last-resort I2V).

---

## 3. Image, language, speech and retrieval models

| Role | Model | Licence | Notes |
|---|---|---|---|
| Image | **SDXL base 1.0** | CreativeML OpenRAIL++-M | Commercial OK with use restrictions; mature IP-Adapter support for character consistency |
| Image | FLUX.1-schnell | Apache-2.0 | Better prompt adherence, 4 steps; GGUF Q4 fits 6 GB |
| Image | FLUX.1-dev | **Non-commercial** | Benchmark only |
| Image | SD 3.5 Medium | Stability Community (≤ $1M revenue) | Not used |
| Consistency | IP-Adapter Plus SDXL (ViT-H) | Apache-2.0 | Reference-image conditioning |
| LLM | **Qwen3-8B** (Ollama `qwen3:8b`, Q4_K_M ≈ 5.2 GB) | Apache-2.0 | Strong multilingual model with Arabic in its training data; JSON-schema output via Ollama |
| LLM | ALLaM-7B-Instruct-preview (HUMAIN/SDAIA) | Apache-2.0 | Arabic-first; candidate for the Phase 2 Arabic comparison |
| TTS | **Chatterbox Multilingual** (Resemble AI, v0.1.7) | MIT | 23 languages incl. Arabic; emotion-exaggeration control; voice cloning from a reference clip |
| TTS | Piper (`ar_JO-kareem`, `en_US-*`) | MIT (voices repo) | CPU, real-time, robotic but clear |
| TTS | XTTS-v2 | **Coqui Public Model Licence (non-commercial)** | Benchmark only; Coqui (the company) shut down in 2024 |
| TTS | Meta MMS-TTS `ara` | **CC-BY-NC-4.0** | Benchmark only |
| STT / alignment | faster-whisper (CTranslate2 Whisper) | MIT | **STT**: transcribes audio → used as QA (WER) |
| Alignment | WhisperX (wav2vec2 forced alignment) / Montreal Forced Aligner | BSD-2 / MIT | **Forced alignment**: word timestamps for given text; not needed because narration is per-scene TTS |
| Retrieval | SigLIP base-patch16-224 | Apache-2.0 | Image–text similarity for semantic reranking |

**TTS vs STT vs alignment (PDF §8.2):** TTS turns *text → speech* (Chatterbox, Piper). STT turns *speech → text* (Whisper). Forced alignment takes *known text + audio → timestamps* (WhisperX, MFA). Our pipeline synthesises narration **one scene at a time**, so each subtitle's timing comes straight from the TTS output length. STT is used only to check intelligibility.

---

## 4. Commercial platforms (PDF §11): status checked 2026-11-30

| Platform | Status (Nov 2026) | API | Price `[P]` | Notes |
|---|---|---|---|---|
| Google Veo 3.1 | Vertex AI: available. **Gemini API previews retired 2026-10-22** → replaced by "Gemini Omni 1.2 Flash" | Vertex AI | Standard ~$0.40/s, Fast ~$0.10/s, Lite ~$0.05/s (720p, with audio) | Quality benchmark leader; native audio |
| Runway | Active | Yes | Gen-4 Turbo ~$0.05/s; Gen-4.5 ~$0.12/s | Strong editing/production workflow |
| Kling AI (Kling 3.0) | Active | Yes | ~$0.084/s (720p std) | Motion realism |
| Luma (Ray 3.2) | Active | Yes | ~$0.045/s 540p · $0.06/s 720p · $0.24/s 1080p | Image animation |
| **OpenAI Sora 2** | **Discontinued**: app closed 2026-04-26, **API shut down 2026-09-24** | None | was $0.10/s (720p); Pro $0.30–0.70/s | **Historical benchmark only** (PDF §11.1) |
| Pika 2.5 | Active | Yes | ~$0.04/s 720p | Creative effects |
| Hailuo / MiniMax | Active | Yes | ~$0.01–0.03/s | Cheapest |
| Seedance (ByteDance) 2.0 | Active | Via BytePlus / resellers | ~$0.045–0.05/s (reseller); official is per-token | Motion quality |
| **Pictory.ai** | Active | API Self-Serve $99/mo (600 video-min) | Consumer: $29 / $59 / $199 per month; **Arabic needs Professional+** | Stock-footage script-to-video, **not generative**. The closest analogue to our Mode B |

Sources: see §7.

**Pictory study (PDF §11.2), summary.** Pictory's pipeline is: script → sentence segmentation → keyword-based stock retrieval (Storyblocks/Getty) → TTS → auto-captions → templates. It doesn't generate footage. Our engine reproduces that whole pipeline with open components, and improves on it in two places:
- **Semantic (SigLIP) reranking** replaces keyword matching.
- **Generative fallback:** when stock footage doesn't match, the engine generates it (T2V/I2V).

**HeyGen and Jogg.ai (reference only, client feedback 2026-12-03).** Both are AI-presenter tools: a script is spoken by a lip-synced avatar, with captions and scene templates. We **take** their product lessons: one script drives voice, captions and scene cuts together; captions follow the spoken words; any single scene can be edited and re-rendered without redoing the video. We **don't build** avatars or lip-sync. That is a different product, and the PDF asks for cinematic scenes that illustrate the text. Pricing and Arabic support were not tested (no sign-up); see §7 for the tested platforms.

---

## 5. Smoke tests on the RTX 3050 6 GB `[M]`

Fixed prompt: *"cinematic wide shot of a fisherman walking on a beach at sunrise, golden light, gentle waves, 35mm film look"*. Negative: *"blurry, distorted, low quality, watermark, text"*. Seed 42.

Raw rows: `bench/results.jsonl` (reproduce with `python bench/smoke.py sdxl wan21_t2v wan22_i2v ltx_t2v ltx_i2v tts`). VRAM peak is polled from `nvidia-smi` once a second, so short spikes may be missed. Every run stayed within the 6 GB card; ComfyUI 0.46 "DynamicVRAM" streams weights from system RAM. All runs took place on 2026-11-30.

### 5.1 Video and image `[M]`

| Model (file) | Mode | Settings | Output | Wall time | **s per output-second** | VRAM peak | Visual verdict |
|---|---|---|---|---|---|---|---|
| **Wan 2.1 T2V-1.3B** fp16 (2.84 GB) + umT5 fp8 | T2V | 832×480, 33 f @16 fps, 30 steps, uni_pc, shift 8, cfg 6 | 2.06 s | 451 s (~12–14.6 s/step) | **219** | 5.51 GB | Strong prompt adherence: golden sunrise, beach, a figure walking along the shoreline, coherent waves. Small subject, no artifacts |
| **Wan 2.2 TI2V-5B** GGUF Q4_K_M (3.4 GB) | I2V | 832×480, 33 f @24 fps, 20 steps, cfg 5 | 1.38 s | 249 s | **181** | 5.93 GB (limit) | Subject identity, silhouette and hat preserved. Natural walking and wave motion, slight horizon shift |
| LTX-Video 2B 0.9.8 distilled fp8 (4.46 GB) + T5 fp8 | T2V | 768×512, 49 f @24 fps, 8 steps, cfg 1 | 2.04 s | 36 s | **18** | 5.35 GB | **Weak semantics**: a generic figure walking *out of the sea*, no fishing context, blown-out sun, softer detail |
| LTX-Video 2B 0.9.8 distilled fp8 | I2V | 768×448, 49 f @24 fps, 8 steps | 2.04 s | 32 s | **16** | 5.61 GB | Good: identity preserved, gentle motion. Comparable to Wan 2.2 at about 11× the speed |
| SDXL base 1.0 (6.94 GB) | T2I | 1024×576, 25 steps dpmpp_2m karras, cfg 6.5 | 1 image | 34 s | — | 5.00 GB | Cinematic, well composed. **Semantic drift**: "fisherman" became an angler with a rod, not nets. Storyboard prompts must spell out objects from the source text |

Contact sheets are in `bench/out/*_sheet.png` (gitignored, so regenerate with the command above).

### 5.2 Speech `[M]`, intelligibility via faster-whisper-medium WER (lower is better)

Test sentence (AR): «مع بزوغ الفجر، خرج الصياد من منزله الصغير المطل على البحر، وحمل شباكه متجهاً نحو قاربه الخشبي.» (EN): Sample 04 first sentence.

| Model | Lang | Audio | Wall time | VRAM | **WER** | Notes |
|---|---|---|---|---|---|---|
| **Piper `ar_JO-kareem-medium`** | AR | 12.0 s | 14.9 s (incl. first-run voice download) | ~0.3 GB (CPU) | **0.059** | Deterministic. The one error (بزوغ→بزور) is likely Whisper's. Slow, clear delivery |
| Chatterbox Multilingual 0.1.7 | AR | 7.0–8.3 s | ~24 s | 3.5 GB | **0.118–0.412** (8 runs, 4 settings × 2 seeds) | Mispronunciations (خرج→كرج, الصياد→السيار) typical of an English-accented reference voice. `cfg_weight=0` didn't fix it reliably |
| **Piper `en_US-lessac-medium`** | EN | 5.7 s | 10 s | — | **0.000** | |
| Chatterbox Multilingual | EN | 6.0 s | 8 s | 4.7 GB | 0.176 | Hallucinated a repeated tail ("…Add morning mist!"). More expressive prosody |

Setup issue found: Chatterbox's watermarker (`resemble-perth`) silently fails without `pkg_resources`, so `setuptools<81` is now pinned in `requirements.txt`.

### 5.3 Language model `[M]`

| Model | Test | Result |
|---|---|---|
| Qwen3-8B Q4_K_M (Ollama 0.40.19, `think:false`) | «مرحبا! عرّف بنفسك في جملة واحدة.» | Fluent MSA reply. **12.6 tok/s** generation, 52.8 tok/s prompt, 7.6 s warm load (first cold load 32 s). Full Arabic analysis evaluation is in Phase 2 |

Pitfall: Arabic sent through `curl -d` in Git Bash on Windows arrived mangled, so the model couldn't read it. Always call the APIs from Python, where UTF-8 is guaranteed.

### 5.4 Arabic understanding & storyboarding: Phase 2 evaluation `[M]`

Method: `bench/eval_llm.py` (see `notebooks/01_llm_arabic_eval.ipynb`). Same six inputs, same prompts and validators, temperature 0.3, Ollama schema-constrained JSON. Recall is the share of the elements the PDF expects for that sample found **in the right analysis field**. Narration is verbatim by construction (the LLM groups clause ids; code checks coverage and order).

**Qwen3-8B (Q4_K_M, `num_ctx` 6144, 6.3 GB → 32% CPU offload):**

| Sample | Recall | Scenes | Est. length | Order check | LLM time |
|---|---|---|---|---|---|
| 01 fisherman (AR) | **1.00** (11/11, all 9 PDF §3.1 elements) | 6 | 46 s | — | 2.7 min |
| 02 old souk (AR, historical) | **1.00** (`historical`, speculation flagged) | 6 | 42 s | — | 2.5 min |
| 03 water cycle (AR, educational) | 0.875 (missed: "cloud formation" not listed as a concept, though it's shown in S04) | 6 | 47 s | ✅ vapour → condensation → rain → rivers | 3.7 min |
| 04 explorer (EN) | **1.00** | 4 | 30 s | — | 3.1 min |
| 05 honeybees (AR, 289 words) | **1.00** | 33 | 4.1 min | ✅ nectar → dance → wax → queen | 27.9 min* |
| 06 Salem (EN, character) | **1.00**; exactly the PDF's 3 scenes + closing aerial; identical bible in every prompt | 4 | 27 s | — | 3.0 min |
| **Mean** | **0.979** | | | | |

\*Sample 05 hit two CUDA OOM restarts while the system had only ~2 GB free RAM (a desktop app's WebView had leaked 13 GB). A clean run takes ~12 min.

**ALLaM-7B-Instruct-preview (Q4_K_M): 0/2 valid storyboards. The run was stopped after two samples because both failure modes were conclusive.**
1. On Arabic input it writes the analysis **in Arabic** even when told to use English, failing validation on all 3 tries per sample. Using it would need an Arabic-language schema plus a separate translation step.
2. Its trained context is **4096 tokens** (Ollama caps it there), below the ~4.5k our storyboard call needs. On Sample 02 the output overflowed it, and llama.cpp kept context-shifting (runaway generation, no valid JSON after 16 min).
3. Verdict: **Qwen3-8B stays the LLM.** ALLaM remains a candidate only for a future Arabic-only analysis stage with short outputs.

**Failure modes found and fixed while tuning (each is a validator or rule now):** the model wrote the analysis in Arabic; prompts came out empty; prompts became meta-labels ("The subject is…"); it invented a time of day; system-prompt examples leaked into the output; it merged scenes below the target count; character references didn't match ids. **Remaining known flaws:** non-visual words in prompts ("scent", "sound"), which T2V ignores; `name_original` sometimes back-translated; the camera-variety rule is only partly followed (3 static shots in Sample 01); an opening scene that carries narration is sometimes described as "silent".

### 5.5 Character consistency: Phase 3, Sample 06 `[M]`

Pipeline (`engine/generate.py: character_scenes`, run with `python bench/phase3.py consistency`):
1. **Reference:** 4 SDXL candidates from the bible (full body, front-facing, grey studio, 1024², seeds `seed..seed+3`). The candidate SigLIP rates closest to the bible text is kept as `outputs/<job>/char_<id>.png`; a person can overwrite that file to override the pick.
2. **Keyframe per scene:** SDXL + IP-Adapter Plus (ViT-H) from that reference, using the scene prompt (which already contains the bible verbatim) and seed `char.seed + scene index`.
3. **I2V per keyframe:** Wan 2.2 TI2V-5B Q4, 49 frames @24 fps (2.04 s), 20 steps, low-motion prompt suffix.
4. **Last-frame chaining** is used only when a scene directly follows one at the same location with the same cast (`chain="auto"`). `chain="all"` is the README fallback and was measured below.

Contact sheet: [`docs/img/consistency_06.jpg`](img/consistency_06.jpg). Row 1: reference + 3 keyframes. Row 2: last frame of each I2V clip. Row 3: the chained fallback.

| Step | Time `[M]` | VRAM peak | Note |
|---|---|---|---|
| 4 reference candidates (1024²) | 209 s total (~50 s each) | ~5.0 GB | + SigLIP pick < 2 s |
| IP-Adapter keyframe (1024×576) | 36–64 s (first one includes loading CLIP-ViT-H + adapter) | ~5.9 GB | about 4 s/it vs 1.2 s/it without the adapter (weights stream from RAM) |
| I2V clip, 49 frames | 246–337 s | 5.96 GB | ≈ 120–165 s per output-second |
| **Whole Sample 06 (3 scenes)** | **≈ 21 min** (209 + 139 + 901 s) | | 1 reference set + 3 keyframes + 3 clips |

**IP-Adapter tuning (sweep on S01/S02, same seed).**
| weight / start_at / end_at | Result |
|---|---|
| no adapter | Correct scenes, but a different boy in each, and a cartoon look (the LLM's negative prompt has no "cartoon") |
| 0.7 / 0.0 / 1.0 and 0.5 / 0.0 / 0.8 | **Copies the reference photo**: grey studio backdrop and the same pose in every scene; the house, lane and garden are lost |
| 0.7 / 0.3 / 1.0 | Scene correct; one keyframe had a semi-transparent "ghost" body |
| **0.6 / 0.2 / 1.0 (chosen)** | Scene correct, same boy in all 3, no ghosting |

The fix is to start the adapter at step 20% so the text prompt sets the composition first. A lower weight alone didn't help.

**Keyframe → I2V vs last-frame chaining (SigLIP, clip mid-frame vs the scene's description):**
| Scene | Keyframe → I2V | Chained from previous clip |
|---|---|---|
| S01 house door | 0.191 | 0.189 (same start) |
| S02 palm-lined lane | **0.097** | 0.047 |
| S03 garden | **0.081** | −0.009 |

Chaining keeps the boy but **can never leave the first location**: I2V animates the start image and does not change the set, so S02 and S03 stay at the house door. Chaining is therefore valid only for same-place continuations (the `auto` rule), not as a general drift fix.

**Observed limits (by eye, all 6 clips):**
1. **Identity within a clip is stable.** No face or clothing drift over 2 s at low motion; the walking boy in S02 keeps his scarf and shorts.
2. **Clothing across scenes:** the hair, red-and-white scarf, white top, checked shorts and sandals persist. In S03 the scarf thins to a strip and the top turns into a long open robe. The original bible says *thobe*, but SDXL drew a shirt with shorts in 3 of 4 candidates, and SigLIP scored thobe vs shirt+shorts as a tie (0.182 vs 0.183). Fine clothing semantics need a human pick or a larger scorer.
3. **Face:** in wide shots the face is ~40 px tall, so identity there means hair + silhouette + clothes. Faces are plausible but generic. In the chained run the face darkens and smears a little more with each generation.
4. **Hands:** no malformed hands at this scale (hands are small and mostly at the sides). Close-ups were not tested.
5. **Look:** IP-Adapter carries over the studio-lit, smooth look of the reference, so keyframes read as CGI/doll-like rather than photographic. A reference shot in natural light would probably help (not tried).
6. **Prop leakage:** bible nouns plus the adapter spawn extra objects (loose sandals lying on the ground in S01/S03).
7. **Prompt adherence:** "green garden with blooming flowers" became pink blossom trees.

### 5.6 Cinematic prompt study (PDF §3.5) `[M]`

Same scene, same seed (7), Wan 2.1 T2V-1.3B, 832×480, 33 frames, 30 steps. **Each variant took 365 s, 5.5–5.7 GB peak.** Grid: [`docs/img/prompt_study.jpg`](img/prompt_study.jpg) (first / middle / last frame per variant). Reproduce with `python bench/phase3.py prompt_study`. SigLIP is the middle frame vs a fixed target description (*"a fisherman walking towards a wooden boat on a beach at sunrise, golden light"*).

| Variant | Prompt added | SigLIP | What changed (by eye) |
|---|---|---|---|
| 1 plain | *"a fisherman walks to his boat on the beach in the morning"* | 0.101 | Flat midday-blue light ("morning" ignored); the man walks beside the boat; static camera; a foliage overhang frames the shot |
| 2 + camera | *"wide shot, slow tracking shot following him from behind"* | **0.138** | The man now walks *toward* the boat with the camera behind him, so the action matches the text best. Light is still flat |
| 3 + lighting & lens | *"golden hour backlight, low sun flare on calm sea, 35mm lens, shallow depth of field, film grain, photorealistic"* | 0.049 | The golden backlit look arrives, but **"35mm / film grain" is taken literally: black film-frame borders**. The subject shrinks to a small silhouette |
| 4 + negative | generic artifact list + *"cartoon, oversaturated, static image, frozen"* | 0.082 | Borders gone and the most cinematic grade (sun flare, warm sea), but the man is now *on* the boat; the camera is still static |

**Takeaways for the storyboard prompts (Phase 2 output feeds this directly):**
1. Camera and action wording improves *semantic* adherence more than style words do. Keep `camera_movement` in the prompt.
2. Lens and film vocabulary is risky with Wan 2.1 1.3B: "35mm / film grain" creates literal film borders. Our generic negative prompt prevents this, so a negative prompt is always sent.
3. Lighting words change the look strongly but turn people into silhouettes. Scenes where a character must be recognisable should avoid "backlight".
4. 33 frames (2 s) is too short to show a "slow tracking" move. Camera motion is mostly visible only in variant 2.
5. Limits of this study: one seed and one scene, and a single SigLIP frame score. The numbers are indicative, not a benchmark (Phase 8 runs 3 prompts on every model).

### 5.7 Render #2: character scenes of Samples 01 and 04 `[M]`

The router isn't built yet (Phase 4), but its first rule ("recurring character → `ai_image_i2v`") already fixes these scenes, so they were rendered from the Phase 2 storyboards with `python -m engine.generate samples/storyboards/01_fisherman_ar.json samples/storyboards/04_explorer_en.json` → `outputs/<job>/clips/`, with each scene's `asset_path`, `source_type`, `provider` and `license` filled into `outputs/<job>/storyboard.json`.

| Sample | Scenes | Reference (4 cand.) | Keyframes | I2V clips | Total | Verdict (by eye) |
|---|---|---|---|---|---|---|
| 01 fisherman | S02, S03, S05 | 158 s | 28–36 s | 244–252 s | 16.5 min | Photorealistic. Same straw hat, grey beard and white tunic in all 3. **S02 failed** (see below) |
| 04 explorer | S02, S03 | 147 s | 28–36 s | 328–358 s | 15 min | Same face, backpack, map and grey/khaki clothes in forest and waterfall; no drift |

**Failures, inputs for Phase 4 QA:**
1. **Sample 01 S02 "The fisherman leaves his house"** (a close-up): the keyframe is a portrait against a studio-grey backdrop (no house), and during I2V the camera drifts onto the net until the fisherman leaves the frame. SigLIP against the full scene prompt gives first/mid/last frames 0.124 / 0.128 / **0.089**, while the good clips score 0.14–0.17 on every frame. **Phase 4 QA must score the last frame too:** I2V failures appear at the end of a clip, so a middle-frame check alone would pass this clip.
2. Close-up prompts make IP-Adapter fall back to the reference's studio backdrop more often than wide prompts do. Candidate fix: a re-roll with a new seed when QA fails (Phase 4 regeneration path).
3. Bible quality from Phase 2 carries straight through. The fisherman bible includes a prop ("carrying a fishing net") despite the permanent-appearance rule, and it has no regional cues, so the man reads as generic or East Asian rather than Arab. Character prompts need culturally specific bible text (an analysis-prompt fix, not a generation fix).

### 5.8 Stock retrieval, semantic rerank and routing: Phase 4 `[M]`

**Sources actually used (2026-12-01):**
- **Pexels:** new API keys are paused.
- **Pixabay:** the key page answered "Rate limit exceeded".

Both are implemented and switch on automatically once a key is in `.env`. Phase 4 ran on the keyless README §3 fallbacks:
- **Wikimedia Commons** for video. Every file carries its own licence; CC0, PD, CC BY and CC BY-SA are accepted, and GFDL is refused.
- **Openverse** for photos. It is limited to licences that allow commercial use and modification.

Licence, author and URL are recorded per asset. **CC BY-SA** (most Commons video) is allowed by default but would make the final video BY-SA; `allow_share_alike: false` in `config.yaml` drops those assets.

**Pipeline** (`engine/retrieve.py: rank`, run with `python -m engine.router <storyboard.json>`):
1. Gather candidates for each of the scene's 2–3 `search_queries` × provider × media type, at most 10 each, deduplicated, with already-used assets excluded. Aspect band for 16:9 is 1.25–2.4: Openverse's "wide" filter returns 5:1 panoramas.
2. **Pass 1:** score one frame per candidate with SigLIP against the scene's **description + full prompt** (not the keywords). **Pass 2:** score extra frames only for the top 6 videos, then average.
3. A **not-footage filter** has two parts: a zero-shot SigLIP check ("a video game screenshot / a map / a satellite image / a chart / a slide with text" vs "a photograph of a real scene") and a **title blocklist** (gameplay, simulation, visualization, animation, render, screenshot, infographic, diagram). Pixels alone missed a top-down 0 A.D. strategy-game capture, which SigLIP rated as a real photo (0.082 vs 0.049); its Commons title gave it away.
4. Router: a passing video beats a passing photo. Each pick is **downloaded and QA'd on the real file** (first/middle/last frames, minimum score). A pick that fails QA, or can't be downloaded, falls through to the next candidate, with at most 3 tries per scene. Every decision is written to `route_reason`, and the full ranking, including QA-failed picks, goes to `outputs/<job>/retrieval.json`.
5. HTTP requests send a User-Agent with a contact URL, as Wikimedia's policy asks. Without one, `upload.wikimedia.org` answered HTTP 429 to every media request; with it, 200 (same file, A/B tested).

**Calibration:** [`notebooks/04_retrieval_rerank.ipynb`](../notebooks/04_retrieval_rerank.ipynb), using 20 hand-labelled pairs spread over the score range (4 relevant).
| Scene text scored against | AUC |
|---|---|
| **description + prompt (README design)** | **0.750** |
| description without the shot prefix | 0.703 |
| first clause only | 0.672 |
| "a photo of" + description | 0.656 |

The threshold sweep gives **0.04 → accuracy 0.90 with 0 wrong accepts**. The README's starting value of 0.10 rejected everything, because long scene texts put real photos at −0.12…+0.09.

AI visuals keep a separate QA threshold of **0.10**, because they are scored against their own prompt. QA scores the first, middle and last frames and keeps the minimum.

**Sample 03 (water cycle) routing (C4 by-eye check), sheet [`docs/img/rerank_03_water_cycle_ar.jpg`](img/rerank_03_water_cycle_ar.jpg):**
| Scene | Route | Why | By eye |
|---|---|---|---|
| S01 ocean at sunrise | T2V (AI clip 1 of 2) | best usable stock −0.025 (26 candidates, 7 filtered) | justified: best was a lake sunset |
| S02 evaporation | T2V (2 of 2) | best 0.035; 16 of 35 filtered (satellite maps) | justified |
| S03 condensation | SDXL + Ken Burns | 1 video passed rerank (0.044), was downloaded, then **failed QA on the file (0.009)**: a frozen water drop | justified, and the QA gate worked |
| S04 vapour → clouds | stock photo (Openverse), 0.056 | | ✓ blue sky with cumulus |
| S05 rain | SDXL + Ken Burns | best 0.025 | justified: nothing better than a single droplet |
| S06 water returning | stock photo, 0.053 | | ✓ aerial surf coastline (ocean, not river) |

**Irrelevant keyword hits rejected** (providers' #1 result for a query; full log in `bench/rerank_rejected_03.txt`):
- "Spilling water on hot grill coal" for *water evaporating into vapor*: −0.090
- A Flickr boardwalk bench for *sunlight warming ocean*: −0.110
- "Computer simulation of star formation" for *cloud formation process*: −0.006
- Cars in a rainy car park for *vapor condensing in clouds*: −0.040
- NOAA ocean-colour and lightning maps: filtered as not footage
- **Rejected after download by QA on the real file:** the frozen drop (S03 0.009, S04 −0.012) and a 1951 black-and-white flood newsreel (S06 0.004)

**Stock-video accept path (smoke test, same code):** a test scene "waves breaking on a sandy beach" chose Commons video 174336538 ("Strong waves from hurricane Erin at White Crest Beach"). It passed QA on the file (0.047) and was recorded as CC BY 4.0, author Magpieturtle, with its URL. The file is VP9 854×480, 16.9 s, and decodes with ffmpeg.

**Other samples (by eye):**
- **Sample 02 (historical souk):**
  - Good: S01 Yemeni old city (0.092), S03 spice sacks, S06 old alley.
  - S02's market is modern (scooters, plastic toys): **anachronistic**, since SigLIP does not penalise the wrong period.
  - S05 shows a Mesoamerican ruin: wrong culture.
  - S04: the European courtyard failed QA on the file (0.037), so the scene went to **T2V**.
  - S06: the 0 A.D. game capture was a candidate, but the title filter now removes it; the old alley photo was chosen.
- **Sample 01:**
  - S01, a misty coastal town at dawn, is good.
  - S04, flat blue water, is weak (no golden light).
  - S06, birds on the sea at sunrise, failed QA at 0.035 although it fits: a **false negative**. The scene went to T2V.
  - QA also re-flagged the drifted I2V clip S02 (0.088 < 0.10) and passed S03/S05 (0.125/0.132).

**Timing `[M]`:** route + retrieve took 96–300 s per sample on a fresh run (API calls, thumbnails, frame grabs and up to 3 QA'd downloads). Warm caches cut that to 37–47 s. QA takes under 2 s.

**Limits found:**
1. **Supply, not ranking, is the bottleneck.** The keyless libraries rarely hold cinematic footage of abstract or educational beats (evaporation, condensation). Half of Sample 03 goes to AI. Pexels/Pixabay would change this; the code is ready for them.
2. **Wikimedia rate-limits anonymous clients** (HTTP 429). This is fixed by a policy-conformant User-Agent with contact info (`HTTP_USER_AGENT` in `.env` overrides it). Large bursts may still be throttled; failed downloads fall through to the next candidate.
3. **SigLIP-base doesn't see period or culture.** Modern markets pass for an "ancient souk". Historical scenes need period words in the scored text, or a stronger scorer.
4. **The 20-pair calibration is small (4 positives).** Two wrong videos (frozen drop, flood newsreel) passed the 0.04 rerank on their thumbnails. The QA gate on the downloaded file is what caught them. In this run no Sample 01–03 scene ended up with stock video: every Commons video that passed rerank failed QA. The positive path is shown by the beach smoke test.

### 5.9 Narration and subtitles: Phase 5 `[M]`

**Diacritics (tashkeel) vs intelligibility.** Piper's Arabic voice runs its own diacritizer (libtashkeel) before espeak-ng. The full Sample 01–03 texts were each synthesized 2× per setting (Piper samples noise), transcribed with faster-whisper-medium, and scored by WER with diacritics stripped on both sides (`bench/phase5.py tashkeel` → `bench/results.jsonl`, `test: tts_ar_tashkeel`).

| Input | Piper tashkeel | S01 fisherman | S02 souk | S03 water cycle |
|---|---|---|---|---|
| plain text | **on (default)** | **0.041 / 0.102** | **0.000 / 0.049** | **0.061 / 0.061** |
| plain text | off | 0.408 / 0.429 | 0.415 / 0.415 | 0.367 / 0.388 |
| hand-diacritized (full tashkeel) | off | 0.102 / 0.122 | — | — |
| hand-diacritized (full tashkeel) | on | 0.061 / 0.061 | — | — |

Findings: without diacritics espeak-ng guesses the vowels and about 40% of words are misheard. The automatic diacritizer gets within noise of hand-written tashkeel, so the pipeline keeps it on and doesn't ask the LLM to diacritize. Hand tashkeel isn't better because Whisper's remaining errors are in consonants (خرج→فرج, الشمس→الشنس), which diacritics don't change. The `pronunciation` map in `config.yaml` (replaced in the TTS input only) is the fix for a specific name or place that's still misread; no sample needed one.

**Pipeline run (`python -m engine.voice`).**

| Sample | Narration WER | Duration (planned → voiced) | TTS time (CPU) | Whisper QA time |
|---|---|---|---|---|
| 01 fisherman (AR) | 0.082 | 46.1 → 37.1 s | 4.5 s | 18.7 s (incl. model load) |
| 04 explorer (EN), `--min-scene 9` | 0.000 | 30.0 → 30.0 s | 1.3 s | 7.8 s |

**Subtitles.** Lines of ≤42 characters (28 for 9:16), balanced, 2 per cue, timed by character share of the scene's real audio. Arabic lines start with RLM. libass (FFmpeg 9.1, HarfBuzz shaper) renders Noto Naskh Arabic connected and right-to-left, with trailing punctuation on the left (`docs/img/subs_01_fisherman_ar_burned.jpg`). Size 40 (at 720 px) read too small for Naskh's x-height, so it's now 52. *Phase 6: cue boundaries now follow Whisper's word times (README §12).*

**Long text (Sample 05, 33 scenes) `[M]`:** the storyboard estimated **246.4 s**; the real narration is **234.1 s** (5% shorter), WER **0.055**; voice 40 s for the whole text on CPU.

### 5.10 Local model benchmark: 3 prompts × 5 models (Phase 8) `[M]`

Same seed and settings for every prompt (Wan2.1 832×480 · 33 frames · 30 steps; Wan2.2 832×480 · 33 · 20; LTX 768×512 / 768×448 · 49 · 8). p1 fisherman on a beach (Phase 1 runs), p2 an Arab souk at dusk, p3 rain on a river. Raw rows: `bench/results.jsonl` (`bench_p2_*`, `bench_p3_*`); notebook `notebooks/02_video_models_bench.ipynb`; contact sheets `docs/img/bench_p{1,2,3}.jpg`. Scores 1–5 are one reviewer's reading of first/middle/last frames (`bench/bench_scores.json`), so they are indicative.

| Model | Licence | Wall s per clip | s per output-s | VRAM peak | Quality | Adherence | Motion |
|---|---|---|---|---|---|---|---|
| SDXL 1.0 (image) | OpenRAIL++ | 32 | — | 5.3 GB | 3.7 | 3.7 | — |
| **Wan2.1 T2V 1.3B** | Apache-2.0 | 400 | 193 | 5.7 GB | **3.7** | 3.0 | 2.0 |
| LTX-Video 2B T2V | LTXV (bars competitors) | **28** | **13** | 5.8 GB | 3.0 | 3.0 | 2.7 |
| **Wan2.2 TI2V 5B Q4 (I2V)** | Apache-2.0 | 299 | 217 | 5.8 GB | 3.0 | **3.7** | 3.0 |
| LTX-Video 2B I2V | LTXV (bars competitors) | **26** | **12** | 5.7 GB | 3.3 | **3.7** | **3.3** |

**Findings**
1. **Every model fits the 6 GB card**, with peaks of 5.3–5.8 GB (ComfyUI streams weights from RAM). The limit is time, not memory.
2. **LTX is 15× faster** than Wan for the same clip length, and its I2V moves the most. Its licence still keeps it out of the shipped pipeline (README §12). It stays the preview and benchmark option.
3. **Wan2.1 T2V gives the most realistic texture but the least motion.** On p2 its frames are almost a still. It also loses small subjects: the p1 fisherman is a few pixels tall.
4. **I2V adherence depends on the SDXL keyframe.** Both I2V models keep its composition (3.7). The weak spots are temporal: Wan2.2 shows colour flicker in the p2 sky, and a dark blob enters at the end of p3. That's why QA scores the **last** frame too (README §12).
5. Speeds vary with the prompt by about ±20%. p1 was slower on Wan2.1 because it was the first run after a model load.

---

## 6. Decision

Decision gate C1 (2026-11-30):

| Role | **Chosen (production default)** | Secondary | Why |
|---|---|---|---|
| T2V | **Wan 2.1 T2V-1.3B** (Apache-2.0) | — | Best semantic adherence of what fits in 6 GB, clean licence. Cost: ~3.6 min of GPU per output-second, so AI clips are rationed by the router (`max_ai_clips`) and batch-rendered overnight |
| I2V | **Wan 2.2 TI2V-5B GGUF Q4_K_M** (Apache-2.0) | LTX-Video 2B distilled, used **only** for fast internal previews | Wan: licence-clean, identity preserved. LTX is ~11× faster with similar I2V quality but its licence bars competing products, so it's never in the shipped pipeline |
| Image | **SDXL base 1.0** | FLUX.1-schnell (not yet tested) | 34 s per keyframe; IP-Adapter path for consistency (Phase 3) |
| TTS AR | **Piper `ar_JO-kareem-medium`** | Chatterbox (expressive mode, WER-gated: up to 3 seeds, keep it only if WER ≤ 0.15, else fall back to Piper) | 7× lower WER, deterministic, runs on CPU so it never competes with the video model for VRAM |
| TTS EN | **Piper `en_US-lessac-medium`** | Chatterbox (same gate) | WER 0 vs 0.18 with a hallucinated tail |
| STT/QA | faster-whisper medium (int8) | — | WER gate and subtitle QA |
| LLM | **Qwen3-8B** (`qwen3:8b`, Ollama) | ALLaM-7B (Phase 2 comparison) | Fluent Arabic, 12.6 tok/s, Apache-2.0 |

**Known limits to carry forward**
1. Wan clips are 2–3 s per render, so a 5 s scene needs a slow-down (`setpts`), a ping-pong loop, or two chained renders. This is already planned in Phase 6.
2. **Measured overnight (2026-11-30/12-01) `[M]`:** Wan 2.1 T2V at **49 frames (3.06 s)** takes 619–659 s per clip (≈ **210 s per output-second**, 5.2–5.4 GB peak, 6/6 succeeded). Wan 2.2 I2V at **49 frames (2.04 s)** takes 248 s (≈ **122 s per output-second**, 5.86 GB peak); 49 frames cost no more than 33, so the fixed load overhead dominates. Six-clip contact sheet: `bench/out/queue_sheet.png`. All clips match their prompts (village at dawn, fisherman with nets and stone house, wooden boat, boat into sunrise, explorer in misty forest, waterfall lake).
3. Arabic has a **male voice only** in Piper. A female Arabic voice needs Chatterbox with a female reference clip (WER-gated), or a commercial benchmark.
4. WER measures intelligibility, not naturalness. A human listening pass on `bench/out/tts_*.wav` is still needed.

---

## 7. Sources
- Hugging Face model cards and licence metadata (API, 2026-11-30) for every model in §2–§3
- [vdf.ai: Best local video generation models 2026](https://vdf.ai/blog/best-local-video-generation-models/)
- [localaimaster.com: Wan 2.2 vs LTX-2 vs HunyuanVideo](https://localaimaster.com/blog/local-ai-video-generation)
- [LTX-2 licence (GitHub)](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) · [LTX licensing explained](https://ltx.io/blog/ltx-licensing-explained)
- [CloudZero: Veo 3 pricing 2026](https://www.cloudzero.com/blog/veo-3-pricing/) · [benchlm.ai: Veo 3.1 API pricing](https://benchlm.ai/media-pricing/veo)
- [costgoat: Sora pricing (discontinued)](https://costgoat.com/pricing/sora) · [unifically: Sora API shutdown](https://unifically.com/blogs/sora-api)
- [apiframe.ai: AI video API pricing 2026](https://apiframe.ai/blog/ai-video-api-pricing-2026) · [invideo: AI video model pricing](https://invideo.io/blog/ai-video-model-pricing/)
- [Vorec: Pictory pricing 2026](https://vorec.ai/blog/pictory-pricing) · [Creatify: Pictory pricing](https://creatify.ai/blog/pictory-pricing-(2026)-plans-credits-and-what-you-ll-actually-pay)
