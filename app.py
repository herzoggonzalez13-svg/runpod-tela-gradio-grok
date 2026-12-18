import gradio as gr
import subprocess
import time
import re
import os
import threading
from pathlib import Path

OUTPUT_DIR = Path("/workspace/outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR = "/workspace/models"
LORAS_DIR = Path(MODELS_DIR) / "loras"
LORAS_DIR.mkdir(exist_ok=True, parents=True)

def get_loras():
    """Busca archivos .safetensors en la carpeta de LoRAs"""
    loras = []
    if LORAS_DIR.exists():
        for f in LORAS_DIR.glob("*.safetensors"):
            loras.append(f.name)
    return sorted(loras)

def generate(prompt, images, steps, seed, width, height, frames, cfg, selected_loras, lora_strength, progress=gr.Progress()):
    if not prompt.strip():
        yield None, "Escribe un prompt"
        return

    valid_images = [img for img in (images or []) if img is not None][:6]
    if len(valid_images) == 0:
        yield None, "Sube al menos 1 imagen de referencia (máximo 6)"
        return

    timestamp = int(time.time())
    output_file = OUTPUT_DIR / f"ref2va_{timestamp}.mp4"

    cmd = [
        "tela", "render",
        "--checkpoint", "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "--quant", "dit=int8",
        "--quant", "text=w4a8",  # Conserva Qwen INT4 para reducir descarga y memoria
        "--quant", "vae-video-dec=int8",
        "--prompt", prompt,
        "--size", f"{width}x{height}",
        "--frames", str(int(frames)),
        "--steps", str(int(steps)),
        "--cfg", str(cfg),
        "--models", MODELS_DIR,
        "-o", str(output_file),
    ]

    if seed is not None and seed >= 0:
        cmd.extend(["--seed", str(int(seed))])

    if selected_loras:
        for lora in selected_loras:
            lora_arg = f"{lora}:{lora_strength}:fold"
            cmd.extend(["--lora", lora_arg])

    for img in valid_images:
        cmd.extend(["--ref", img])

    # Forzamos a tela a no usar barras dinámicas para que Python pueda leer los pasos
    env = os.environ.copy()
    env["TELA_NO_PROGRESS"] = "1"

    progress(0.01, desc="Iniciando motor...")
    yield None, "⏳ 0s — Iniciando motor tela..."

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env
        )
    except Exception as e:
        yield None, f"Error al lanzar tela: {e}"
        return

    start_time = time.time()
    last_line = ["Esperando instrucciones de tela..."]
    step_info = ["Calculando..."]

    # Hilo de lectura en segundo plano para no congelar el reloj
    def read_output():
        for line in iter(proc.stdout.readline, ""):
            if line.strip():
                clean_line = line.strip()
                last_line[0] = clean_line[-80:] # Guardamos los últimos 80 caracteres
                
                # Buscamos patrones de pasos (ej: "5/16", "Step 5", "50%")
                m = re.search(r"(\d+)\s*/\s*(\d+)", clean_line)
                pct_m = re.search(r"(\d+)%", clean_line)
                
                if m:
                    step_info[0] = f"Paso {m.group(1)} de {m.group(2)}"
                elif pct_m:
                    step_info[0] = f"Progreso: {pct_m.group(1)}%"

    thread = threading.Thread(target=read_output)
    thread.daemon = True
    thread.start()

    # Reloj animado para evitar la ansiedad del congelamiento
    dots = ["", ".", "..", "..."]
    dot_index = 0

    while proc.poll() is None:
        elapsed = int(time.time() - start_time)
        anim = dots[dot_index % 4]
        dot_index += 1
        
        status_text = (
            f"⏳ Generando{anim} ({elapsed}s)\n\n"
            f"Último log:\n{last_line[0]}\n\n"
            f"Progreso:\n{step_info[0]}"
        )
        yield None, status_text
        time.sleep(2) # Actualizamos cada 2 segundos

    thread.join(timeout=1)
    proc.stdout.close()
    log_out = "\n".join([last_line[0]]) # Log final simplificado

    if proc.returncode == 0 and output_file.exists():
        progress(1.0, desc="¡Listo!")
        yield str(output_file), f"✅ 100% — ¡Video generado con éxito en {int(time.time() - start_time)} segundos!\n\nÚltimo log:\n{log_out}"
    else:
        yield None, f"❌ Error (código {proc.returncode}). Revisa la terminal del Pod."


with gr.Blocks(title="MiniMax-H3 Ref2VA | tela") as demo:
    gr.Markdown("""
    # MiniMax-H3 — Solo Referencia (Ref2VA)
    **Máximo 6 imágenes** de referencia.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            prompt = gr.Textbox(label="Prompt", lines=6, placeholder="Describe la escena usando las referencias...")
            images = gr.File(label="Imágenes de referencia (máx. 6)", file_count="multiple", file_types=["image"], type="filepath")

            with gr.Row():
                steps = gr.Slider(1, 28, value=16, step=1, label="Steps")
                cfg = gr.Slider(1.0, 3.5, value=1.5, step=0.1, label="CFG")

            with gr.Row():
                seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
                frames = gr.Slider(25, 241, value=49, step=8, label="Frames")

            with gr.Row():
                width = gr.Slider(512, 1024, value=768, step=64, label="Ancho")
                height = gr.Slider(512, 1024, value=432, step=64, label="Alto")

            gr.Markdown("### Opciones Avanzadas (LoRAs Múltiples)")
            with gr.Row():
                lora_names = gr.CheckboxGroup(choices=get_loras(), label="Seleccionar LoRAs (puedes marcar varios)")
            with gr.Row():
                lora_strength = gr.Slider(0.1, 1.5, value=1.0, step=0.1, label="Fuerza Global de los LoRAs")

            btn = gr.Button("Generar con Referencias", variant="primary", size="lg")

        with gr.Column(scale=1):
            video = gr.Video(label="Resultado", height=420)
            log = gr.Textbox(label="Estado / Progreso", lines=14, interactive=False)

    btn.click(
        fn=generate,
        inputs=[prompt, images, steps, seed, width, height, frames, cfg, lora_names, lora_strength],
        outputs=[video, log],
        show_progress="full"
    )

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        allowed_paths=["/workspace/outputs"],
    )
