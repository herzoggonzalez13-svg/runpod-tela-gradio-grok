import gradio as gr
import subprocess
import time
import os
from pathlib import Path

OUTPUT_DIR = Path("/workspace/outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
MODELS_DIR = "/workspace/models"
LORAS_DIR = Path(MODELS_DIR) / "loras"
LORAS_DIR.mkdir(exist_ok=True, parents=True)

def get_loras():
    """Busca archivos .safetensors en la carpeta de LoRAs"""
    loras = ["None"]
    if LORAS_DIR.exists():
        for f in LORAS_DIR.glob("*.safetensors"):
            loras.append(f.name)
    return loras

def generate(prompt, images, steps, seed, width, height, frames, cfg, lora_name, lora_strength):
    if not prompt.strip():
        return None, "Escribe un prompt"

    valid_images = [img for img in (images or []) if img is not None][:6]

    if len(valid_images) == 0:
        return None, "Sube al menos 1 imagen de referencia (máximo 6)"

    timestamp = int(time.time())
    output_file = OUTPUT_DIR / f"ref2va_{timestamp}.mp4"

    cmd = [
        "tela", "render",
        "--checkpoint", "minimax-h3-ref2va-int4.safetensors",
        "--quant", "dit=w4a8",
        "--prompt", prompt,
        "--size", f"{width}x{height}",
        "--frames", str(int(frames)),
        "--steps", str(int(steps)),
        "--cfg", str(cfg),
        "--models", MODELS_DIR,
        "-o", str(output_file)
    ]

    if seed is not None and seed >= 0:
        cmd.extend(["--seed", str(int(seed))])

    # Lógica para agregar el LoRA si se seleccionó uno
    if lora_name and lora_name != "None":
        # Usamos el modo 'branch' que es el recomendado para estos LoRAs
        lora_arg = f"{lora_name}:{lora_strength}:branch"
        cmd.extend(["--lora", lora_arg])

    for img in valid_images:
        cmd.extend(["--ref", img])

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800) # Subimos a 30 min

        if result.returncode == 0 and output_file.exists():
            return str(output_file), f"✓ Generado con {len(valid_images)} referencias\n\n{result.stdout[-1800:]}"
        else:
            error_msg = (result.stderr or "") + "\n" + (result.stdout or "")
            return None, f"Error:\n{error_msg[-2500:]}"

    except subprocess.TimeoutExpired:
        return None, "Timeout: la generación tardó demasiado (>30 min)"
    except Exception as e:
        return None, f"Excepción: {str(e)}"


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
                steps = gr.Slider(8, 28, value=16, step=1, label="Steps")
                cfg = gr.Slider(1.0, 3.5, value=1.5, step=0.1, label="CFG")

            with gr.Row():
                seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
                frames = gr.Slider(25, 240, value=49, step=8, label="Frames") # Subido a 240

            with gr.Row():
                width = gr.Slider(512, 1024, value=768, step=64, label="Ancho")
                height = gr.Slider(512, 1024, value=432, step=64, label="Alto")

            # --- NUEVA SECCIÓN DE LORAS ---
            gr.Markdown("### Opciones Avanzadas (LoRA)")
            with gr.Row():
                lora_name = gr.Dropdown(choices=get_loras(), value="None", label="Seleccionar LoRA")
                lora_strength = gr.Slider(0.1, 1.5, value=1.0, step=0.1, label="Fuerza del LoRA")

            btn = gr.Button("Generar con Referencias", variant="primary", size="lg")

        with gr.Column(scale=1):
            video = gr.Video(label="Resultado", height=420)
            log = gr.Textbox(label="Log", lines=14, interactive=False)

    btn.click(fn=generate, inputs=[prompt, images, steps, seed, width, height, frames, cfg, lora_name, lora_strength], outputs=[video, log])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False, allowed_paths=["/workspace/outputs"])
