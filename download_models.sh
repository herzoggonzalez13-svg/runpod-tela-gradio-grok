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
    # CAMBIO AQUÍ: hf download en vez de huggingface-cli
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

echo ""
echo "✓ Modelos Ref2VA listos (~30 GB)"
tela doctor || true
