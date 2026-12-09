#!/bin/bash
set -e

echo ">>> Descargando modelos (si faltan)..."
/workspace/download_models.sh

echo ""
echo ">>> Levantando tela serve (puerto 8765)..."
tela serve \
    --listen 0.0.0.0:8765 \
    --checkpoint minimax-h3-ref2va-int4.safetensors \
    --models /workspace/models \
    --spark on &

sleep 15

echo ">>> Levantando Gradio (puerto 7860)..."
python /workspace/app.py
