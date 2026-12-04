# Engine: FastAPI + Gradio UI, TTS (Piper / Chatterbox), Whisper QA, SigLIP rerank, FFmpeg composition.
# The LLM (Ollama) and the diffusion models (ComfyUI) run in their own containers: docker-compose.yml, docs/SERVER.md.
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 HOST=0.0.0.0 PORT=8000
RUN apt-get update && apt-get install -y --no-install-recommends software-properties-common curl \
 && add-apt-repository -y ppa:deadsnakes/ppa && apt-get update \
 && apt-get install -y --no-install-recommends python3.11 python3.11-venv ffmpeg \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN python3.11 -m venv /venv && /venv/bin/pip install --no-cache-dir -r requirements.txt
ENV PATH=/venv/bin:$PATH
COPY . .
# Bake the CJK subtitle font and every Piper voice in config.yaml into the image (no download at the first job).
RUN bash setup_models.sh fonts \
 && python -c "from engine import voice; from engine.analyze import LANGS; [voice.load_voice(k) for k, v in LANGS.items() if v['voice'] != 'chatterbox']"
EXPOSE 8000
CMD ["python", "app.py"]
