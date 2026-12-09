#!/bin/bash
# Quitamos 'set -e' para que un fallo en un modelo no apague todo el contenedor
set -x # Muestra los comandos en el log de RunPod

MODELS_DIR="${TELA_MODELS:-/workspace/models}"

# Crear carpetas correctamente
mkdir -p "$MODELS_DIR/diffusion_models" "$MODELS_DIR/text_encoders" "$MODELS_DIR/vae" "$MODELS_DIR/loras" "$MODELS_DIR/refmods"

echo "========================================"
echo " Descargando solo modelos Ref2VA (INT4)"
echo "========================================"

# Text Encoder
if [ ! -f "$MODELS_DIR/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors" ]; then
    echo ">>> Descargando Text Encoder..."
    hf download sfumato-ai/MiniMax-H3-INT4 \
        text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors \
        --local-dir "$MODELS_DIR"
fi

# Video + Audio VAE
if [ ! -f "$MODELS_DIR/vae/minimax_h3_video_vae_int8_convrot.safetensors" ]; then
    echo ">>> Descargando Video + Audio VAE..."
    hf download Comfy-Org/MiniMax-H3 \
        vae/minimax_h3_video_vae_int8_convrot.safetensors \
        vae/minimax_h3_audio_vae_fp32.safetensors \
        --local-dir "$MODELS_DIR"
fi

# Solo Ref2VA INT4
if [ ! -f "$MODELS_DIR/diffusion_models/minimax-h3-ref2va-int4.safetensors" ]; then
    echo ">>> Descargando DiT Ref2VA INT4..."
    hf download sfumato-ai/MiniMax-H3-INT4 \
        dit/minimax-h3-ref2va-int4.safetensors \
        --local-dir /tmp/h3-ref2va
    
    # Mover el archivo a la carpeta correcta
    mv /tmp/h3-ref2va/dit/minimax-h3-ref2va-int4.safetensors "$MODELS_DIR/diffusion_models/"
    rm -rf /tmp/h3-ref2va
fi

echo "========================================"
echo " Descargando LoRAs Adicionales"
echo "========================================"

LORAS_DIR="$MODELS_DIR/loras"

# LoRA 1 (Civitai)
if [ ! -f "$LORAS_DIR/civitai_lora_1.safetensors" ]; then
    echo ">>> Descargando LoRA 1 de Civitai..."
    wget -q --show-progress -O "$LORAS_DIR/civitai_lora_1.safetensors" "https://civitai.red/api/download/models/3453951?token=$CIVITAI_TOKEN"
fi

# LoRA 2 (Hugging Face)
if [ ! -f "$LORAS_DIR/HMNSFW-AIO-V2.5.safetensors" ]; then
    echo ">>> Descargando LoRA 2 de Hugging Face..."
    wget -q --show-progress -O "$LORAS_DIR/HMNSFW-AIO-V2.5.safetensors" "https://huggingface.co/Hearmeman/minimax-h3-loras/resolve/main/HMNSFW-AIO-V2.5.safetensors"
fi

# LoRA 3 (Civitai)
if [ ! -f "$LORAS_DIR/civitai_lora_3.safetensors" ]; then
    echo ">>> Descargando LoRA 3 de Civitai..."
    wget -q --show-progress -O "$LORAS_DIR/civitai_lora_3.safetensors" "https://civitai.red/api/download/models/3499342?token=$CIVITAI_TOKEN"
fi

# LoRA 4 (Huggings)
if [ ! -f "$LORAS_DIR/pika_h3_flex_ref2va_v1_bf16.safetensors" ]; then
    echo ">>> Descargando pika_h3_flex_ref2va_v1_bf16..."
    wget -q --show-progress -O "$LORAS_DIR/pika_h3_flex_ref2va_v1_bf16.safetensors" "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/pika_h3_flex_ref2va_v1_bf16.safetensors"
fi

# LoRA 5 (Huggings)
if [ ! -f "$LORAS_DIR/h3-realism-people-t2v-i2v-r2v.safetensors" ]; then
    echo ">>> Descargando h3-realism-people-t2v-i2v-r2v de Huggings..."
    wget -q --show-progress -O "$LORAS_DIR/h3-realism-people-t2v-i2v-r2v.safetensors" "https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA/resolve/main/h3-realism-people-t2v-i2v-r2v.safetensors"
fi

# LoRA 6: AnyFlow 2.0 (H3 Ref2VA, 4 pasos) — versión safetensors de Sfumato
if [ ! -f "$LORAS_DIR/anyflow2_h3_ref2va_33b_4step_bf16.safetensors" ]; then
    echo ">>> Descargando AnyFlow 2.0 LoRA (safetensors)..."
    wget -q --show-progress -O "$LORAS_DIR/anyflow2_h3_ref2va_33b_4step_bf16.safetensors" \
        "https://huggingface.co/sfumato-ai/AnyFlow2-H3-safetensors/resolve/main/anyflow2_h3_ref2va_33b_4step_bf16.safetensors"
fi

echo ""
echo "✓ Modelos y LoRAs listos"
tela doctor || true
