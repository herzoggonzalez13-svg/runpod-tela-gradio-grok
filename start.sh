#!/bin/bash

echo ">>> Descargando modelos (si faltan)..."
/workspace/download_models.sh

echo ">>> Levantando Gradio (puerto 7860)..."
# CAMBIO AQUÍ: Eliminado 'tela serve'. Usamos 'exec' para que RunPod controle el proceso.
exec python /workspace/app.py
