# Deliverable 06 — Cost & Infrastructure Report

**Date:** 2026-12-04 · **Test machine:** RTX 3050 Laptop 6 GB, i5-13th gen, 16 GB RAM, Windows 11.
**Tags:** `[M]` measured on the test machine · `[P]` projected. Cloud prices were checked on **2026-12-04** (sources in §8).
**Reproduce:** `python bench/phase9_cost.py` prints the §1 table from `outputs/*/timings.json`, plus the projection model behind §3–§5, and runs a self-check against the measured runs.

---

## 1. Measured on the RTX 3050 6 GB `[M]`

Compute seconds per stage for every job rendered in this project. *AI render* is the sum of all character references, keyframes, I2V clips, T2V clips and SDXL stills, including ones rendered in an earlier phase. Regenerations are excluded.

| Job | Lang | Mode | Scenes | Video s | LLM s | Stock+QA s | AI render s | Voice+QA s | Compose s | **Total min** | s per video-s | Visual mix |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01_fisherman_ar | ar | hybrid | 6 | 37.1 | 161 | 16 | 1602 | 11 | 10 | **30.0** | 49 | 3 I2V · 1 T2V · 2 stock |
| 02_souk_ar | ar | hybrid | 6 | 38.4 | 151 | 193 | 630 | 12 | 12 | **16.6** | 26 | 1 T2V · 5 stock |
| 03_water_cycle_ar | ar | hybrid | 6 | 38.2 | 224 | 316 | 1330 | 11 | 11 | **31.5** | 50 | 2 T2V · 2 stills · 2 stock |
| 04_explorer_en | en | hybrid | 4 | 30.0 | 185 | 46 | 898 | 6 | 8 | **19.1** | 38 | 2 I2V · 2 stock |
| 05_honeybees_ar_segment | ar | hybrid | 5 | 36.6 | — | 45 | 1205 | 9 | 10 | **21.1** | 35 | 2 T2V · 3 stock |
| 06_character_en | en | hybrid | 4 | 26.5 | 177 | 10 | 1664 | 7 | 7 | **31.1** | 70 | 3 I2V · 1 T2V |
| 07_lantern_zh | zh | fast_demo | 4 | 30.0 | 128 | 0 | 425 | 73 | 10 | **10.6** | 21 | 4 stills |
| 08_homeloan_hi | hi | hybrid | 19 | 106.3 | 837 | 848 | 2024 | 57 | 28 | **63.2** | 36 | 2 T2V · 17 stills |
| c7_palm_grove_ar | ar | fast_demo | 6 | 35.5 | 187 | 56 | 311 | 10 | 12 | **9.6** | 16 | 5 stills · 1 stock |
| c9_rehearsal1_potter_ar | ar | fast_demo | 7 | 42.2 | 213 | 133 | 565 | 28 | 17 | **15.9** | 23 | 6 stills · 1 stock |
| c9_rehearsal2_potter_ar | ar | fast_demo | 6 | 39.6 | 178 | 22 | 412 | 10 | 13 | **10.6** | 16 | 5 stills · 1 stock |

Sample 05's full storyboard (33 scenes, 289 words) took 1,674 s of LLM time, including two OOM restarts (~12 min when clean), and its full 234 s narration took 40 s to voice.

**Unit costs `[M]`** (seconds on this laptop):

| Unit | Seconds | Source |
|---|---|---|
| LLM analysis + storyboard | ≈ 30 per scene (150–220 per 30–40 s video) | table above |
| Stock search + rerank + QA'd download | ≈ 40 per scene, cold cache (5–10 warm) | table above |
| SDXL still (Ken Burns) | 26–82, typically 30–40 | `t2i_*` timings |
| Character reference (4 candidates) | 147–209 | MODEL_COMPARISON §5.5 |
| Keyframe + Wan 2.2 I2V clip (2 s) | 280–390 | MODEL_COMPARISON §5.5, §5.7 |
| Wan 2.1 T2V clip (49 frames, 3.06 s) | 602–659 | MODEL_COMPARISON §6 |
| Voice (Piper, CPU) + Whisper QA | 1–5 per scene + ~6–20 | table above |
| Compose (FFmpeg) | 7–28 per video | table above |

**Electricity `[M]` + `[P]`.** During both rehearsals (0.44 h) the GPU board drew **27 W on average, 70 W at peak** (`nvidia-smi`, every 2 s), or **12 Wh** of GPU energy for two videos. The rest of the laptop isn't metered; we assume ~40 W `[P]`. At **₹8/kWh** (upper domestic slab; national average ₹5–7 `[P]`):
- a `fast_demo` video (~13 min) uses ≈ 15 Wh ≈ **₹0.12**;
- a 30-minute hybrid video uses ≈ 50 Wh ≈ **₹0.40**.

On owned hardware, the cost is the laptop's time, not its power.

**Retry rate `[M]`:** 5 manual scene regenerations over 104 rendered scenes ≈ **5%**. QA flags more scenes than that (README §11), but most flags are false negatives on landscapes, so they don't cost a re-render.

**Run-to-run variation `[M]`:** the same paragraph took 15.9 min, then 10.6 min. The first run paid for cold caches (stock search 133 s vs 22 s) and a character reference (150 s).

## 2. Cost formula

```
cost/video = Σ_stage (gpu_seconds × $/gpu_second) × (1 + retry_rate) + storage + licensing + overhead
```

| Term | Value used |
|---|---|
| `gpu_seconds` | laptop seconds from §1 ÷ GPU speed-up (§4) |
| `$/gpu_second` | cloud $/h ÷ 3600 (§4), checked 2026-12-04 |
| `retry_rate` | 0.05 `[M]` |
| `storage` | final deliverables ≈ 15 MB per 40 s video; the job folder with intermediates is 25–182 MB `[M]`. S3-class storage ≈ $0.023/GB-month `[P]`, so 1,000 one-minute videos ≈ 25 GB of finals ≈ **$0.60/month**. Negligible |
| `licensing` | **$0**: Apache/MIT/OpenRAIL models, CC0 music, CC0/CC BY/CC BY-SA stock (attribution recorded per scene). Pexels/Pixabay are free with attribution |
| `overhead` | human review of QA-flagged scenes: ~1 min per regenerate in `fast_demo`. Not priced here |

## 3. Seven approaches, cost per finished video `[P]`

GPU work priced on a **RunPod Secure Cloud RTX 4090 ($0.89/h)**, assumed **4.5× faster** than the laptop (§4), with the 5% retry rate. Laptop minutes come from the same model, which is calibrated on §1.

| Approach | 30 s | 1 min | 3 min | 5 min | 10 min |
|---|---|---|---|---|---|
| 1 Commercial API, every shot generated (Hailuo $0.02/s … Veo 3.1 Fast $0.10/s) | $0.60–3.00 | $1.20–6.00 | $3.60–18.00 | $6.00–30.00 | $12–60 |
| 2 Self-hosted open-source, every scene Wan 2.1 T2V | $0.19 | $0.38 | $1.14 | $1.90 | $3.80 |
| 3 Self-hosted open-weight, every scene LTX 2B T2V | $0.02 | $0.04 | $0.11 | $0.19 | $0.37 |
| 4 Stock-only (+ SDXL stills where stock misses) | $0.03 | $0.05 | $0.16 | $0.27 | $0.55 |
| 5 I2V-only (keyframe → Wan 2.2 every scene) | $0.11 | $0.20 | $0.59 | $0.97 | $1.94 |
| **6 Hybrid (default)** | **$0.13** | **$0.17** | **$0.35** | **$0.46** | **$0.73** |
| 7 Local + cloud mix (laptop: LLM, stock, voice, compose; cloud: AI clips only) | $0.11 | $0.13 | $0.22 | $0.24 | $0.30 |

| Laptop minutes per video (6 GB) | 30 s | 1 min | 3 min | 5 min | 10 min |
|---|---|---|---|---|---|
| Stock-only / `fast_demo` | 8 | 16 | 47 | 79 | 158 |
| Hybrid | 38 | 50 | 101 | 133 | 212 |
| I2V-only | 30 | 58 | 170 | 281 | 560 |
| All T2V | 55 | 110 | 330 | 550 | 1,099 |

**Reading the table:**
- **Commercial APIs** cost 7–35× more than hybrid per minute and send the text to a third party. They are the quality ceiling (Veo, Kling), not the default.
- **All-T2V** scales linearly at ~10 GPU-minutes per output minute on a 4090. Hybrid caps T2V at 2 clips per video, so a 10-minute video costs 5× less than all-T2V.
- **LTX (open-weight)** is the cheapest generative option, but its licence bars products that compete with Lightricks. That rules it out for a Grids video SaaS (README §12).
- **Stock-only** is cheapest, but the keyless libraries filled only about half of the scenes in Samples 01–03 and none of the 19 in the Hindi finance text, and they can't keep a character consistent. Hybrid uses stock first and generates only what stock can't cover.
- **Local + cloud mix** is cheapest for a team that already owns a workstation: only the diffusion renders go to a rented GPU.

**Batches, hybrid, 1-minute videos:** 100 videos ≈ **$17** and 1,000 ≈ **$174** on RunPod 4090s `[P]`. On one laptop, the same 100 videos would take ≈ 84 GPU-hours (3.5 days), so the laptop is a development box, not a production tier.

## 4. GPU tiers

### 4.1 What runs at each tier

| VRAM | Example GPUs | What runs | Compromises |
|---|---|---|---|
| **6 GB `[M]`** | RTX 3050 Laptop | Everything in this repo: Wan 2.1 1.3B (832×480, 33–49 frames), Wan 2.2 5B **GGUF Q4**, SDXL + IP-Adapter, LTX 2B fp8; qwen3:8b with 32% on the CPU | One model at a time (unload between stages); ComfyUI streams weights from RAM; 2–3 s clips, slowed or looped to 5 s; ≈ 210 s per output-second for T2V; 30–40 s hybrid video in 17–32 min |
| 8 GB `[P]` | RTX 4060, 3070 | Same models, less offload; Wan 2.2 5B fp8 with ComfyUI offload (the official low-VRAM path); qwen3:8b fully on the GPU | Still one model at a time; 480p |
| 16 GB `[P]` | RTX 4080, A4000/A4500 | Wan 2.2 5B at 1280×704 (its native 720p) with offload; FLUX.1-schnell fp8; HunyuanVideo 1.5 with offload (licence-restricted) | 14B video models only with heavy offload; LLM and diffusion still swap |
| **24 GB `[P]`** | **RTX 4090, L4, A10** | **Wan 2.1/2.2 14B fp8** at 480p/720p with offload; **81-frame (5 s) clips**; qwen3:14b; LLM + SDXL resident together | 14B at 720p is slow (minutes per second of video); one job at a time. **Recommended first production tier** |
| 48 GB `[P]` | L40S, RTX 6000 Ada, A6000 | Wan 14B 720p without offload; HunyuanVideo v1 at 544p (45 GB); the LLM and the video model resident together | Cost/h 1.2–2× a 4090; same single-job queue unless the small models are split |
| 80 GB `[P]` | A100 80 GB, H100 | Wan 2.2 A14B bf16 at 720p native; HunyuanVideo at 720p (60 GB); Mochi; **LoRA training per character**; 2–3 concurrent small-model jobs | Highest $/h; worth it only at high volume or for training |

### 4.2 Cost per 1-minute hybrid video on each tier `[P]`

Speed-ups are relative to the 6 GB laptop. The 4.5× for the 4090 class is derived from Wan's published RTX 4090 time for 5 s of 480p (~4 min) against our measured ≈ 18 min for the same 5 s. The A100, H100 and L4 factors are scaled from public relative throughput, so treat them as estimates.

| GPU / provider | $/h | Speed-up | Min per video | **$ per video** | $ per 100 | $ per 1,000 |
|---|---|---|---|---|---|---|
| RTX 4090, Vast.ai (median) | 0.50 | 4.5× | 11.1 | **$0.10** | $10 | $98 |
| RTX 4090, RunPod Secure | 0.89 | 4.5× | 11.1 | **$0.17** | $17 | $174 |
| L4 24 GB, GCP g2-standard-4 | 0.70 | 2× | 25.1 | $0.31 | $31 | $307 |
| L40S, RunPod Secure | 1.09 | 4.5× | 11.1 | $0.21 | $21 | $213 |
| L40S, DigitalOcean | 1.57 | 4.5× | 11.1 | $0.31 | $31 | $306 |
| L40S, AWS g6e.xlarge | 1.86 | 4.5× | 11.1 | $0.36 | $36 | $363 |
| A100 80 GB, Vast.ai (median) | 0.84 | 6× | 8.4 | $0.12 | $12 | $123 |
| A100 80 GB, RunPod Secure | 2.19 | 6× | 8.4 | $0.32 | $32 | $320 |
| H100, RunPod Secure | 4.39 | 9× | 5.6 | $0.43 | $43 | $428 |
| H100, DigitalOcean | 4.41 | 9× | 5.6 | $0.43 | $43 | $430 |
| H100, AWS p5 (per GPU) | 6.88 | 9× | 5.6 | $0.67 | $67 | $671 |
| H100, GCP a3 (per GPU) | 10.98 | 9× | 5.6 | $1.07 | $107 | $1,071 |

**Readings:**
- For this workload, **24 GB consumer-class GPUs give the best cost per video**. The H100 is the fastest, but at 2.5–6× the cost per video, it pays only when latency matters more than cost.
- Hyperscalers (AWS, GCP) cost 2–6× more than RunPod and Vast.ai for the same GPU. Their value is compliance and integration.
- Vast.ai is the cheapest marketplace, but hosts vary. Use verified hosts and keep model weights on a persistent volume.
- Rates move monthly. RunPod Community Cloud is cheaper still (4090 $0.34/h) but less reliable.

## 5. Recommendation

**Use hybrid mode as the default, on a 24 GB GPU (RTX 4090 or L40S class).** The numbers support it:
- **Quality and meaning:** stock where it passes semantic rerank and QA (real footage), I2V where a character must stay the same person, and T2V only for the 2 scenes per video that neither covers. All samples were produced this way (README §11).
- **Cost:** **$0.13–0.73 per video** from 30 s to 10 min on a rented 4090 `[P]`, against **$1.20–6.00 per minute** for commercial APIs. It stays nearly flat with length because the T2V budget is capped, while all-T2V grows linearly ($3.80 for 10 min).
- **Time:** ~11 min per finished minute on a 4090 `[P]`, versus 50 min on the 6 GB laptop `[M]`-calibrated.
- **For the live demo and previews,** use `fast_demo` (stock + SDXL stills): 10–16 min for a 40 s Arabic video on the laptop `[M]`.
- **To grow:** add Pexels/Pixabay keys first (more stock means fewer AI renders), then more 4090/L40S workers behind a load balancer, then 48–80 GB cards when Wan 14B 720p or per-character LoRA training is needed.

## 6. Infrastructure

### 6.1 Deployment (Docker)

These files are written but not yet built: there's no Docker on the development laptop. Full guide: [SERVER.md](SERVER.md).
- **`Dockerfile` (engine):** CUDA runtime + Python 3.11 + FFmpeg + the project `requirements.txt`; Piper voices and fonts are baked into the image; serves `python app.py` on :8000.
- **`deploy/comfyui.Dockerfile`:** ComfyUI + ComfyUI-GGUF + IPAdapter Plus, pinned to the tested commits. Weights live in a volume.
- **`docker-compose.yml`:** engine + Ollama + ComfyUI on one GPU, on a private network. Only the engine port is published, behind nginx or Caddy for TLS. `API_KEY` is required on any public bind.

### 6.2 Model caching

| Store | Size `[M]` | Policy |
|---|---|---|
| ComfyUI weights (Wan 2.1, Wan 2.2 Q4, SDXL, IP-Adapter, LTX) | 33 GB | `setup_models.sh` once (resumable) → volume |
| Ollama `qwen3:8b` | 5.2 GB | `ollama pull` once → volume |
| Engine models (Piper voices, Whisper, SigLIP, Chatterbox) | 0.8 GB + HF cache | First job downloads; kept in the `hf-cache` volume |
| Stock cache (`cache/`) | 0.14 GB | Keyed by provider and id; reused across jobs (a warm cache cut stock search from 133 s to 22 s `[M]`) |

### 6.3 Queue

One in-process FIFO worker per GPU owns all GPU work. API jobs, single-step calls and UI clicks share it, so two jobs never race for VRAM. Status is reported via `GET /jobs/{id}` (queued → stage → progress %). To scale, run one engine container per GPU behind a load balancer with shared storage for `outputs/`. Each worker keeps its own queue, so no external broker is needed until there are several workers.

### 6.4 GPU monitoring

- `nvidia-smi dmon -s pucvmet -d 5` for power, utilisation, clocks, memory, ECC and temperature.
- `nvidia-smi --query-gpu=power.draw,memory.used,utilization.gpu --format=csv -l 2` gave the §1 power figures.
- Every job writes `timings.json` (per-stage seconds) and `storyboard.json` (QA scores, route reasons), which are the inputs to this report. Alert on the stage-time p95 and on QA-flag rate.
- Keep laptops on a cooling stand in performance mode: thermal throttling skews timings.

### 6.5 Storage

Per job: final MP4 (~15 MB per 40 s at 720p), SRT, VTT, WAV and JSON, plus intermediates (clips, keyframes, normalised scenes), 25–182 MB in total `[M]`. Keep finals and the storyboard permanently (the storyboard is the audit trail of sources and licences). Purge intermediates after N days; regenerating a scene only needs the storyboard and the scene's own files.

## 7. Limits of this report

- Cloud speed-ups are **projected**, not measured: no cloud GPU was rented. The 4090 factor rests on one published Wan benchmark.
- The projection model assumes about half the scenes miss stock and 30% have a recurring character. Both vary with the text (§1: abstract texts miss stock completely).
- Laptop power covers the GPU board only; the rest of the system is assumed.
- Commercial API prices are from public pages and resellers (MODEL_COMPARISON §4, checked 2026-11-30). Nothing was bought.

## 8. Sources (checked 2026-12-04)

- RunPod: [hackceleration.com RunPod pricing 2026](https://hackceleration.com/labs/runpod-pricing) · [northflank.com RunPod GPU pricing](https://northflank.com/blog/runpod-gpu-pricing)
- Vast.ai: [markaicode.com Vast.ai pricing, Nov 2026](https://markaicode.com/pricing/vast-ai-pricing/) · [joulemath.com GPU rental prices, Oct 2026](https://joulemath.com/blog/gpu-rental-prices-h100-h200-a100-rtx-4090-october-2026/)
- AWS: [thundercompute.com EC2 GPU instances, Oct 2026](https://www.thundercompute.com/blog/ec2-gpu-instances) · [inferencehub.org AWS GPU pricing](https://inferencehub.org/gpus/providers/aws)
- GCP: [thundercompute.com Google Cloud GPU instances](https://www.thundercompute.com/blog/google-cloud-gpu-instances) · [cloudprice.app GPU pricing 2026](https://cloudprice.app/blog/gpu-pricing-across-providers-2026-h100-a100-l4)
- DigitalOcean: [docs.digitalocean.com Droplet pricing](https://docs.digitalocean.com/products/droplets/details/pricing/) · [gpucloudcost.com DigitalOcean pricing](https://gpucloudcost.com/digitalocean-pricing)
- Electricity: [globalpetrolprices.com India electricity prices](https://www.globalpetrolprices.com/India/electricity_prices/)
- Commercial video APIs: [MODEL_COMPARISON §7](MODEL_COMPARISON.md#7-sources)
- Wan 2.1 reference speed: Wan 2.1 model card (RTX 4090, 1.3B, 5 s 480p ≈ 4 min), via MODEL_COMPARISON §2
