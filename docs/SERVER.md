# Running the Engine on a Dedicated Server

How to run the Grids AI Cinematic Engine on your own GPU server, call it from your own software, and get narration, subtitles, scenes and music in sync in any supported language.

## 1. What runs on the server

Everything runs on one Linux GPU server that you control. There are three containers on a private Docker network, and only the engine is reachable from outside.

```
 your backend / CMS / app ──HTTPS──► nginx or Caddy (TLS) ──► engine :8000   (API key required)
                                                                │  FastAPI REST API + web UI (/ui)
                                                                │  TTS · Whisper QA · SigLIP · FFmpeg
                                                     ┌──────────┴──────────┐
                                                     ▼                     ▼
                                               ollama :11434         comfyui :8188      (internal only)
                                               LLM (qwen3:8b)        SDXL · Wan · LTX
```

All AI models run locally on the server: the LLM, image and video diffusion, text-to-speech, speech recognition and image scoring. No text, audio or video is sent to an AI service.

There is one optional outside call: the **stock-footage search** (Pexels, Pixabay, Wikimedia Commons, Openverse). It sends only short English search phrases such as "fisherman boat at dawn", never your text. If you want zero outside calls, use `mode: all_ai`; every scene is then generated on your GPU, which is slower.

## 2. The modules

| Module | Role |
|---|---|
| `api.py` | **The server interface.** A REST API with API-key auth. It queues jobs, reports progress, and serves the finished files. |
| `app.py` | Starts the API together with the web UI (`/ui`, password = API key) in one process. Both share one GPU queue. |
| `engine/analyze.py` | Language detection, splitting the text into clauses, then the LLM analysis and storyboard. The narration is never rewritten: it is the original text, word for word. |
| `engine/router.py` | Decides per scene: stock footage, AI video, or AI image + camera motion. |
| `engine/retrieve.py` | Stock search, semantic ranking (SigLIP), licence tracking, QA. |
| `engine/generate.py` | ComfyUI client: text-to-image, text-to-video, image-to-video, character reference images. |
| `engine/voice.py` | Narration per scene (Piper / Chatterbox) and a Whisper check of what was actually spoken. |
| `engine/subtitles.py` | SRT / VTT / ASS subtitles timed to the spoken words. Right-to-left and CJK aware. |
| `engine/compose.py` | FFmpeg: transitions, burned-in subtitles and AI/stock labels, music lowered under the voice, loudness normalised to −16 LUFS. |
| `engine/pipeline.py` | Runs the whole chain; also used on the command line. |
| `config.yaml` | Settings, including the **`languages` table**: one row per language. |
| `Dockerfile`, `deploy/comfyui.Dockerfile`, `docker-compose.yml` | Server deployment. |

## 3. Install on the server

**Requirements:**
- Ubuntu 22.04/24.04
- An NVIDIA GPU with a recent driver
- Docker with the NVIDIA Container Toolkit

The engine was developed and measured on a 6 GB laptop GPU. For production, plan for 24 GB or more: video rendering is the slow stage and scales with GPU size.

```bash
git clone <repo> && cd grids-ai-cinematic-engine
cp .env.example .env            # set API_KEY (long random string); PEXELS_API_KEY / PIXABAY_API_KEY for stock
docker compose up -d --build
docker compose exec ollama ollama pull qwen3:8b
docker compose run --rm -e COMFY=/comfy comfyui bash /setup/setup_models.sh   # ~35 GB of model weights, resumable
curl -H "X-API-Key: $API_KEY" http://localhost:8000/      # {"status": "ok", ...}
```

These things download once and then stay on the server's disk:
- The Chatterbox, Whisper and SigLIP weights download on the first job and are kept in the `hf-cache` volume.
- The Piper voices and fonts are built into the engine image.

After that, the server can run without internet, except for the optional stock search.

Put nginx or Caddy in front of port 8000 for HTTPS. The engine refuses to listen on a public address unless `API_KEY` is set.

## 4. Calling it from your software

Every request sends the header `X-API-Key`. The interactive reference is at `https://<server>/docs`.

```bash
# 1. Start a video (returns at once)
curl -X POST https://<server>/jobs -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{
  "text": "Al amanecer, el viejo pescador empujó su pequeña barca hacia el mar en calma...",
  "language": "es",            # optional: detected from the text when omitted
  "aspect_ratio": "16:9",      # 16:9 | 9:16 | 1:1
  "mode": "hybrid",            # hybrid | stock_only | all_ai | i2v_only | fast_demo
  "target_s": 45,              # optional length in seconds
  "exports": ["9:16"]          # optional extra formats
}'
# → {"job_id": "job_1a2b3c4d", "status_url": "/jobs/job_1a2b3c4d"}

# 2. Poll for status, stage, progress %, scenes, and file links when done
curl -H "X-API-Key: $KEY" https://<server>/jobs/job_1a2b3c4d

# 3. Download
curl -H "X-API-Key: $KEY" -O https://<server>/jobs/job_1a2b3c4d/download/final_16x9.mp4
#    also: subs.srt, subs.vtt, narration.wav, storyboard.json

# Redo one scene (new prompt, source or narration); the other scenes are kept
curl -X POST https://<server>/jobs/job_1a2b3c4d/scenes/S03/regenerate -H "X-API-Key: $KEY" \
     -H "Content-Type: application/json" -d '{"prompt": "wide shot of the harbour at sunrise"}'
```

The GPU processes one job at a time, first in, first out. Extra requests wait in the queue, and their status shows `queued`. To process more jobs at the same time, add GPU servers behind a load balancer; each server keeps its own queue.

## 5. Languages

Set the language per request with `language`, or leave it out to detect it from the text.

| Code | Language | Voice | Voice licence | Measured error rate¹ | Subtitle font | Direction |
|---|---|---|---|---|---|---|
| `ar` | Arabic | Piper kareem (auto-tashkeel) | see dataset² | 0.06 | Noto Naskh Arabic | RTL |
| `en` | English | Piper lessac | Blizzard licence² | 0.05 | Noto Sans | LTR |
| `he` | Hebrew | Piper saspeech | see dataset² | 0.33 | Noto Sans Hebrew | RTL |
| `ur` | Urdu | Piper fasih | MIT | 0.33–0.46³ | Noto Naskh Arabic | RTL |
| `hi` | Hindi | Piper rohan | CC BY 4.0 (IIT Madras IndicTTS)² | 0.21–0.29³ | Noto Sans Devanagari | LTR |
| `es` | Spanish | Piper davefx | CC0 | 0.04 | Noto Sans | LTR |
| `pt` | Portuguese (BR) | Piper faber | CC0 | 0.09 | Noto Sans | LTR |
| `nl` | Dutch | Piper pim | CC0 | 0.05 | Noto Sans | LTR |
| `zh` | Chinese (Mandarin) | Chatterbox Multilingual | MIT | 0.03 | Noto Sans CJK SC | LTR |
| `ja` | Japanese | Chatterbox Multilingual | MIT | 0.13 | Noto Sans CJK JP | LTR |
| `ko` | Korean | Chatterbox Multilingual | MIT | 0.19 → 0.00⁴ | Noto Sans CJK KR | LTR |

¹ Whisper `medium` transcript of the generated voice compared with the source text, on a two-sentence test (`bench/languages_av.py`). The measure is word error rate, and character error rate for Chinese, Japanese and Korean. 0 = perfect. A high number can come from Whisper itself, not only the voice: Whisper's Hebrew and Urdu are weaker.
² Check the dataset terms before commercial use.
³ Piper's Urdu and Hindi voices vary from take to take. Most mismatches are spelling variants in Whisper's Urdu / Hindi (सुबा vs सुबह, शान्त vs शांत).
⁴ The Korean audio is correct. The 0.19 came only from word spacing ("밀어 넣었다" vs "밀어넣었다"); Korean is now scored per character.

**Adding a language** means adding one row to `config.yaml` `languages`. The row gives:
- the voice: a Piper voice, or `chatterbox` for its 23 languages
- the subtitle font
- RTL yes/no
- the ISO 639-2 code
- the speech rate
- the disclaimer text

Whisper (QA) and the LLM already cover about 100 languages. Some voices are not used because they are not cleared for commercial use: Piper's Japanese, Korean and two of its Hindi voices (CC BY-NC-SA), and its Chinese voice (unknown licence). Chatterbox Hindi was measured too, but its error rate was 0.50 against Piper's 0.21–0.29.

## 6. How the sync works

Everything follows one timeline, so the voice, subtitles, pictures and music cannot drift apart:

1. **The narration is the source text, word for word.** The text is split into clauses, and each scene narrates its own clauses in order.
2. **Scene lengths come from the real audio.** Each scene is voiced separately and lasts its audio length + 0.4 s, or longer if a total length was requested. Scene *k* starts at the sum of the earlier scene lengths.
3. **Subtitles follow the spoken words.** Whisper times every spoken word. A subtitle changes in the pause between two words, not at a guessed point, and one subtitle never runs across the end of a sentence.
4. **Pictures fit the scene exactly.** Each clip is cut, slowed or looped to its scene's length. Transitions start exactly at the scene boundaries, so the video length equals the narration length (checked on every render).
5. **Music is lowered automatically while someone speaks**, then the whole mix is normalised to broadcast loudness (−16 LUFS).
6. **Delivery:** subtitles are burned into the video, also included as a separate subtitle track tagged with the language, and delivered as `.srt` / `.vtt` files.

## 7. Security and control

- **API key** on every API route (constant-time compare), and the same key protects the web UI.
- Input text limited to 20,000 characters; job ids validated; downloads confined to the job folder; uploaded images re-encoded.
- Ollama and ComfyUI are not published outside the Docker network.
- All outputs stay in `./outputs` on the server. Every scene records its source and licence in `storyboard.json`.
- Nothing updates itself:
  - ComfyUI and its custom nodes are pinned to tested commits.
  - Model files are fixed downloads.
  - Python packages come from `requirements.txt`.
  - Pin the `ollama/ollama` image tag in `docker-compose.yml` before going live.

## 8. Known limits

- **Docker:** the Docker files follow the setup tested on the development machine but have not yet been built on a Linux server. The first deployment should be done together.
- **Language detection:** Spanish, Portuguese, Dutch and English are told apart by common words, so send `language` for very short texts.
- **People's appearance:** when the text doesn't say where it takes place, the people follow the culture of the text's language (an Arabic text gets Arab characters). State the place or people in the text to get anything else.
- **Chatterbox:** it can run on after the text. A runaway take (over 2.5× the expected length) is re-done automatically with a new seed.
- **Throughput:** one GPU = one job at a time.
