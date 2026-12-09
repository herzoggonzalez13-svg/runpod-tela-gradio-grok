# MiniMax-H3 Ref2VA + tela (RunPod)

Docker listo para correr **MiniMax-H3** en modo **Referencia (Ref2VA)** usando el motor **tela**.

- Solo modo referencia
- Máximo **6 imágenes** de referencia
- Descarga automática de modelos (~30 GB)
- Interfaz Gradio

## Uso en RunPod

1. Crea un Pod con GPU **24GB+** (recomendado: RTX 4090 / A6000 / L40)
2. Container Disk: **60 GB** mínimo
3. Expón el puerto **7860**
4. Usa esta imagen o construye desde este repo

### Variables recomendadas
- Network Volume montado en `/workspace` (para no volver a descargar los modelos)

## Construcción local

```bash
git clone https://github.com/TU_USUARIO/tela-ref2va-runpod.git
cd tela-ref2va-runpod
docker build -t tela-ref2va .
