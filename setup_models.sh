#!/usr/bin/env bash
# Downloads every model weight used by the engine into ComfyUI's models folder.
# Resumable (curl -C -). Usage: COMFY=/path/to/ComfyUI bash setup_models.sh [group...]
# Groups: wan21 sdxl wan22 ltx ipadapter   (default: all) · fonts (engine side: CJK subtitle font)
set -euo pipefail
COMFY="${COMFY:-$HOME/Projects/ComfyUI}"
M="$COMFY/models"
HF=https://huggingface.co

get() { # get <dest-subdir> <filename> <url>
  mkdir -p "$M/$1"
  echo ">> $1/$2"
  curl -L --fail --retry 5 -C - -o "$M/$1/$2" "$3"
}

wan21() {
  get diffusion_models wan2.1_t2v_1.3B_fp16.safetensors "$HF/Comfy-Org/Wan-2.1/resolve/main/split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors"
  get text_encoders umt5_xxl_fp8_e4m3fn_scaled.safetensors "$HF/Comfy-Org/Wan-2.1/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors"
  get vae wan_2.1_vae.safetensors "$HF/Comfy-Org/Wan-2.1/resolve/main/split_files/vae/wan_2.1_vae.safetensors"
}
sdxl() {
  get checkpoints sd_xl_base_1.0.safetensors "$HF/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors"
}
wan22() {
  get unet Wan2.2-TI2V-5B-Q4_K_M.gguf "$HF/QuantStack/Wan2.2-TI2V-5B-GGUF/resolve/main/Wan2.2-TI2V-5B-Q4_K_M.gguf"
  get vae wan2.2_vae.safetensors "$HF/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors"
}
ltx() {
  get checkpoints ltxv-2b-0.9.8-distilled-fp8.safetensors "$HF/Lightricks/LTX-Video/resolve/main/ltxv-2b-0.9.8-distilled-fp8.safetensors"
  get text_encoders t5xxl_fp8_e4m3fn_scaled.safetensors "$HF/comfyanonymous/flux_text_encoders/resolve/main/t5xxl_fp8_e4m3fn_scaled.safetensors"
}
ipadapter() {
  get ipadapter ip-adapter-plus_sdxl_vit-h.safetensors "$HF/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors"
  get clip_vision CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors "$HF/h94/IP-Adapter/resolve/main/models/image_encoder/model.safetensors"
}

fonts() {  # CJK subtitle font (19 MB, kept out of git); the other fonts ship in assets/fonts. Not in the default groups.
  local f
  f="$(dirname "$0")/assets/fonts/NotoSansCJK-Regular.ttc"
  [ -f "$f" ] || curl -L --fail --retry 5 -o "$f" https://github.com/notofonts/noto-cjk/raw/main/Sans/OTC/NotoSansCJK-Regular.ttc
}

for g in "${@:-wan21 sdxl wan22 ltx ipadapter}"; do for x in $g; do "$x"; done; done
echo "ALL DONE"
