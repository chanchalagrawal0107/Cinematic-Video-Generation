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

---

## 5. Smoke tests on the RTX 3050 6 GB `[M]`

Fixed prompt: *"cinematic wide shot of a fisherman walking on a beach at sunrise, golden light, gentle waves, 35mm film look"*. Negative: *"blurry, distorted, low quality, watermark, text"*. Seed 42.

_Results are filled in by `bench/smoke.py` → `bench/results.jsonl`._

<!-- SMOKE_RESULTS -->

---

## 6. Decision

<!-- DECISION -->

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
