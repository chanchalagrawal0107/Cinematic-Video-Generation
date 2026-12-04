# ComfyUI (diffusion server) with the two custom nodes the workflows use, pinned to the commits tested in this project.
# Model weights are not in the image: they live in the `comfy-models` volume (fill it with setup_models.sh, docs/SERVER.md).
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv git curl \
 && rm -rf /var/lib/apt/lists/*
ARG COMFY_REF=77a66bf GGUF_REF=6ea2651 IPADAPTER_REF=a0f451a
RUN git clone https://github.com/comfyanonymous/ComfyUI /comfy && git -C /comfy checkout $COMFY_REF \
 && git clone https://github.com/city96/ComfyUI-GGUF /comfy/custom_nodes/ComfyUI-GGUF && git -C /comfy/custom_nodes/ComfyUI-GGUF checkout $GGUF_REF \
 && git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus /comfy/custom_nodes/ComfyUI_IPAdapter_plus \
 && git -C /comfy/custom_nodes/ComfyUI_IPAdapter_plus checkout $IPADAPTER_REF
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 \
 && /venv/bin/pip install --no-cache-dir -r /comfy/requirements.txt -r /comfy/custom_nodes/ComfyUI-GGUF/requirements.txt
WORKDIR /comfy
EXPOSE 8188
# Bound to the compose network only (no published port): the engine is its only client.
CMD ["/venv/bin/python", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
