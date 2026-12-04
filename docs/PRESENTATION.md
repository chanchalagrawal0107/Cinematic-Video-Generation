---
marp: true
title: Grids AI Cinematic Engine
paginate: true
---

# Grids AI Cinematic Engine
### Arabic text → cinematic video, fully self-hosted

Storyboard · stock + local AI video · Arabic narration · synced RTL subtitles · one MP4

RTX 3050 laptop, 6 GB VRAM · no commercial AI API · 2026-12-04

<!-- Speaker: 20 s. One sentence on the goal; the live demo comes at the end. -->

---

## 1. What did we build?

A pipeline that turns a paragraph into a finished 720p video:

1. **Understands** the text (local LLM): place, time, mood, characters, actions
2. **Storyboards** it: scenes, English cinematic prompts, camera and lighting
3. **Chooses a source per scene**: stock footage, AI still + camera move, image-to-video, or text-to-video
4. **Narrates** in the source language and **subtitles** it, timed to the spoken words
5. **Composes**: transitions, ducked music, −16 LUFS, AI/stock labels on every shot

REST API + web UI · scene-level regenerate · 16:9, 9:16 and 1:1 · 11 languages

---

## Architecture

```
text ─► analysis (Qwen3-8B) ─► storyboard JSON ─► router per scene
                                                   ├─ stock (SigLIP rerank + QA on file)
                                                   ├─ SDXL still + Ken Burns
                                                   ├─ SDXL+IP-Adapter keyframe → Wan 2.2 I2V
                                                   └─ Wan 2.1 T2V (budgeted)
     ─► SigLIP QA ─► Piper voice + Whisper WER/word times ─► SRT/VTT/ASS ─► FFmpeg ─► MP4
```

- Every model is its **own local server** (Ollama, ComfyUI): swap a model by changing config, not code
- **The storyboard JSON is the job state**: no database; regenerate = edit one scene
- **One GPU = one FIFO queue** shared by the API and the UI

---

## 2. Which models, and why these?

| Role | Model | Licence | Why |
|---|---|---|---|
| LLM | Qwen3-8B (Ollama) | Apache-2.0 | Fluent Arabic, JSON schema output; ALLaM-7B failed 0/2 |
| T2V | Wan 2.1 T2V-1.3B | Apache-2.0 | Best adherence that fits 6 GB |
| I2V | Wan 2.2 TI2V-5B GGUF Q4 | Apache-2.0 | Keeps identity from the keyframe |
| Image | SDXL 1.0 + IP-Adapter Plus | OpenRAIL++ | Character keyframes |
| Voice | Piper (Chatterbox for zh/ja/ko) | MIT / dataset | Arabic WER 0.06 vs 0.12–0.41 |
| QA / rerank | SigLIP · faster-whisper | Apache / MIT | Meaning checks, word timing |

LTX-Video is **15× faster** but its licence bars competing products, so it's **preview only**.

---

## 3. How is the Arabic meaning preserved?

- **The LLM never rewrites the narration.** Code splits the text into clauses, the LLM only groups clause ids into scenes, and a validator enforces *every clause, once, in order*
- Analysis recall vs the PDF's expected elements: **0.979** over 6 samples `[M]`
  - Sample 01: all 9 elements · Sample 03: evaporation → condensation → rain → rivers, in order
- Historical texts get `speculative_notes` and an on-screen **"historically inspired"** card
- Piper's auto-diacritizer: Arabic narration WER **0.00–0.10** (0.40 without it)

<!-- Speaker: this is the 20% "Arabic & semantics" criterion. Verbatim narration is a guarantee, not a hope. -->

---

## 4. Stock or AI? How does each scene choose?

Rule-based router, with the reason written into every scene (`route_reason`):

1. Recurring character → **keyframe → I2V** (identity matters)
2. Stock passes semantic rerank **and** QA on the downloaded file → **stock** (cheapest, real)
3. T2V budget left (default 2 per video) → **Wan 2.1 T2V**
4. Otherwise → **SDXL still + camera move**

SigLIP scores the **scene description + prompt**, not keywords: AUC 0.75, threshold 0.04 → **0 wrong accepts** on 20 labelled pairs. Rejected keyword hits: "hot grill coal" for *evaporation*, a star simulation for *clouds*.

---

## 5. How do characters stay consistent?

Reference image (best of 4) → **SDXL + IP-Adapter** keyframe per scene (weight 0.6, **start at 20%**) → **Wan 2.2 I2V**

![w:900](img/consistency_06.jpg)

- Same boy across house → lane → garden; stable within each clip
- Starting the adapter at step 0 copied the reference photo, so 20% lets the prompt set the scene first
- **Limit:** two characters in one frame swap clothing → regional IP-Adapter (roadmap)

---

## 6. Is the footage really AI-generated and self-hosted?

- **Wan 2.1 T2V** and **Wan 2.2 I2V** run in ComfyUI on the laptop GPU. No video API anywhere
- Standalone evidence: `bench/out/wan21_t2v.mp4` (451 s for 2 s) · `bench/out/wan22_i2v.mp4`
- Benchmark, 3 prompts × 5 models `[M]`:

| Model | GPU-s per output-s | VRAM peak |
|---|---|---|
| Wan 2.1 T2V 1.3B | 193 | 5.7 GB |
| Wan 2.2 I2V 5B Q4 | 217 | 5.8 GB |
| LTX 2B T2V / I2V (preview only) | 13 / 12 | 5.8 GB |

- Every shot carries an **"AI-generated · Wan2.1"** or **"Stock · Commons — author"** label, and `source_type` + licence in the JSON

---

## 7. How are voice, subtitles and pictures kept in sync?

One timeline, three rules:
1. **Scene length = its real narration audio + 0.4 s.** Scene *k* starts at the sum of the earlier ones
2. **Subtitles change in the pauses between spoken words** (Whisper word timestamps), never across a sentence end
3. **Each clip is cut, slowed or looped to its scene.** Transitions start exactly at boundaries, and compose **fails** if the picture ends early

Arabic: Noto Naskh, connected and RTL (libass + HarfBuzz) · music ducked under the voice · −16 LUFS

---

## Results: six samples `[M]`

| Sample | Length | Sources | WER |
|---|---|---|---|
| 01 Arabic nature (fisherman) | 37.1 s | 2 stock · 3 I2V · 1 T2V | 0.10 |
| 02 Arabic historical (souk) | 38.4 s | 5 stock · 1 T2V · disclaimer card | 0.02 |
| 03 Arabic educational (water cycle) | 38.2 s | 2 stock · 2 T2V · 2 stills | 0.08 |
| 04 English cinematic (explorer) | 30.0 s | 2 stock · 2 I2V | 0.00 |
| 05 Long Arabic (289 words) | 234 s narration + 36.6 s segment | 33-scene storyboard | 0.055 |
| 06 Character consistency | 26.5 s | 3 I2V · 1 T2V | 0.01 |

Plus 9:16 and 1:1 exports, and 11 languages tested (Hindi, Chinese, Hebrew…)

---

## 8. What does it cost?

`cost/video = Σ stage GPU-seconds × $/GPU-second × (1 + retry rate) + storage + licensing`

| Per finished video | 30 s | 1 min | 10 min |
|---|---|---|---|
| **Hybrid on a rented RTX 4090** `[P]` | $0.13 | **$0.17** | $0.73 |
| Same, all scenes Wan T2V `[P]` | $0.19 | $0.38 | $3.80 |
| Commercial APIs (Hailuo … Veo 3.1 Fast) `[P]` | $0.60–3.00 | $1.20–6.00 | $12–60 |
| Laptop, electricity only `[M]` | under ₹1 | under ₹1 | a few ₹ |

Hybrid stays cheap as videos grow: the T2V budget is capped per video. Details: `docs/COST_INFRA.md`

---

## 9. What hardware does it need, and how does it scale?

- **6 GB `[M]`:** everything runs (ComfyUI streams weights), but slowly: 30–40 s hybrid video in **17–32 min**, `fast_demo` in **~10 min**
- **24 GB (RTX 4090 / L40S) `[P]`:** ~4.5× faster, 5 s clips, Wan 14B fp8: **~11 min per finished minute**
- **48–80 GB `[P]`:** Wan 14B 720p native, LLM and video side by side, per-character LoRA training
- **Scale out:** one engine container per GPU behind a load balancer. Docker stack ready (`docs/SERVER.md`)

---

## 10. What are the limits, and what's next?

**Limits today**
- Slow local T2V (≈ 210 s per output second on 6 GB) and 2–3 s clips
- Free stock libraries miss abstract beats; SigLIP-base can't see period or culture
- Two-character scenes swap clothing; abstract texts (spoken advice) get generic shots

**Roadmap**
- **30 days:** 24 GB server, Pexels/Pixabay keys, 5 s clips, stronger QA scorer
- **60 days:** Wan 14B 720p, LoRA per character, regional IP-Adapter, WhisperX karaoke subtitles
- **90 days:** Remotion title templates, multi-GPU workers, multi-tenant SaaS

---

## Live demo

1. Open `/ui`, paste an **unseen Arabic paragraph**, mode `fast_demo`
2. Watch the stages: analyze → route_retrieve → render → voice → compose (~10 min; rehearsed `[M]`)
3. Show the storyboard table: sources, QA scores, **why each source was chosen**
4. **Regenerate one scene** with a new prompt (~1 min); the others stay byte-identical
5. Open pre-rendered Samples 01 and 06 for the full-AI hybrid quality

**Backup:** the pre-rendered samples and a screen recording of the rehearsal

<!-- Speaker: start the demo job first, then present slides 2-10 while it runs. -->
