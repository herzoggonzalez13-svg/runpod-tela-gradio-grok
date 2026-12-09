#!/bin/bash
set -e

MODELS_DIR="${TELA_MODELS:-/workspace/models}"
mkdir -p "$MODELS_DIR"/{diffusion_models,text_encoders,vae,loras,refmods}

echo "========================================"
echo " Descargando solo modelos Ref2VA (INT4)"
echo "========================================"

# Text Encoder
if [ ! -f "$MODELS_DIR/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors" ]; then
    echo ">>> Descargando Text Encoder..."
    huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
        text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors \
        --local-dir "$MODELS_DIR" --local-dir-use-symlinks False
fi

# Video + Audio VAE
if [ ! -f "$MODELS_DIR/vae/minimax_h3_video_vae_int8_convrot.safetensors" ]; then
    echo ">>> Descargando Video + Audio VAE..."
    huggingface-cli download Comfy-Org/MiniMax-H3 \
        vae/minimax_h3_video_vae_int8_convrot.safetensors \
        vae/minimax_h3_audio_vae_fp32.safetensors \
        --local-dir "$MODELS_DIR" --local-dir-use-symlinks False
fi

# Solo Ref2VA INT4
if [ ! -f "$MODELS_DIR/diffusion_models/minimax-h3-ref2va-int4.safetensors" ]; then
    echo ">>> Descargando DiT Ref2VA INT4..."
    huggingface-cli download sfumato-ai/MiniMax-H3-INT4 \
        dit/minimax-h3-ref2va-int4.safetensors \
        --local-dir /tmp/h3-ref2va --local-dir-use-symlinks False

    mv /tmp/h3-ref2va/dit/minimax-h3-ref2va-int4.safetensors "$MODELS_DIR/diffusion_models/"
    rm -rf /tmp/h3-ref2va
fi

echo ""
echo "✓ Modelos Ref2VA listos (~30 GB)"
tela doctor || true
