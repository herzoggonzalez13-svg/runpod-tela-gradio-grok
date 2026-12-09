#!/bin/bash

echo ">>> Descargando modelos (si faltan)..."
# Ahora llamamos a la ruta segura /app
/app/download_models.sh

echo ">>> Levantando File Manager en puerto 8080 (opcional)..."
uv tool run copyparty -p 8080 --allow-csrf -v /workspace::rw &

echo ">>> Levantando Gradio (puerto 7860)..."
# Ejecutamos la app desde /app
exec python /app/app.py
