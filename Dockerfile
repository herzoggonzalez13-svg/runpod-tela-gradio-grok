# ============================================
# MiniMax-H3 Ref2VA + tela — RunPod Ready
# Solo referencia (máximo 6 imágenes)
# ============================================

FROM nvidia/cuda:12.8.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV TELA_MODELS=/workspace/models
ENV HF_HOME=/workspace/hf_cache
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl wget ca-certificates git python3 python3-pip python3-venv \
    libgomp1 ffmpeg aria2 \
    && rm -rf /var/lib/apt/lists/*

# Instalar tela
RUN curl -fsSL https://raw.githubusercontent.com/sfumato-ai/tela/main/install.sh | \
    TELA_CUDA=cu128 TELA_INSTALL_DIR=/usr/local sh

RUN tela --version

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir \
    "huggingface_hub[cli]" \
    gradio \
    openai \
    httpx \
    pillow

# 🔥 CREAMOS /app PARA EL CÓDIGO Y PROTEGERLO DEL VOLUMEN
WORKDIR /app

COPY download_models.sh /app/download_models.sh
COPY start.sh /app/start.sh
COPY app.py /app/app.py

# Limpiamos los saltos de línea de Windows usando sed
RUN sed -i 's/\r$//' /app/start.sh /app/download_models.sh

# Damos permisos de ejecución
RUN chmod +x /app/download_models.sh /app/start.sh

EXPOSE 7860 8765 8080

# El volumen solo afecta a /workspace, no a /app
VOLUME ["/workspace/models", "/workspace/outputs"]

# Instalar 'uv' para CopyParty (opcional)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

# Ejecutamos el script desde la ruta segura /app
CMD ["/bin/bash", "/app/start.sh"]
