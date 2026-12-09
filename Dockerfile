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

WORKDIR /workspace

COPY download_models.sh /workspace/download_models.sh
COPY start.sh /workspace/start.sh
COPY app.py /workspace/app.py

RUN sed -i 's/\r$//' /workspace/start.sh /workspace/download_models.sh

RUN chmod +x /workspace/download_models.sh /workspace/start.sh

EXPOSE 7860 8765

VOLUME ["/workspace/models", "/workspace/outputs"]

# Instalar 'uv' para poder lanzar CopyParty fácilmente
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"
# (Opcional) Puedes exponer el puerto 8080 si quieres ser explícito
EXPOSE 8080

# CAMBIO AQUÍ: Usar bash explícitamente para evitar errores de ejecución
CMD ["/bin/bash", "/workspace/start.sh"]
