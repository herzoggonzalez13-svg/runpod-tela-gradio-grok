import gradio as gr
import subprocess
import time
import os
import re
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


def generate(prompt, images, steps, seed, width, height, frames, cfg, selected_loras, lora_strength):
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
        "--checkpoint", "minimax-h3-ref2va-int4.safetensors",
        "--quant", "dit=w4a8",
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
            lora_arg = f"{lora}:{lora_strength}:branch"
            cmd.extend(["--lora", lora_arg])

    for img in valid_images:
        cmd.extend(["--ref", img])

    yield None, "0% — Iniciando render..."

    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except Exception as e:
        yield None, f"Excepción al lanzar tela: {e}"
        return

    log_lines = []
    last_pct = -1
    last_emit = time.time()

    for line in iter(proc.stdout.readline, ""):
        log_lines.append(line)

        m = re.search(r"(?:step\s*)?(\d+)\s*/\s*(\d+)", line, re.IGNORECASE)
        if m:
            done, total = int(m.group(1)), int(m.group(2))
            if total > 0 and 0 <= done <= total:
                pct = int(done / total * 100)
                if pct >= last_pct + 10 or pct == 100:
                    last_pct = pct
                    last_emit = time.time()
                    short = line.strip()[-70:]
                    yield None, f"{pct}% — {short}"
                    continue

        if time.time() - last_emit >= 5:
            last_emit = time.time()
            short = line.strip()[-70:]
            yield None, f"{max(last_pct, 0)}% — {short}"

    proc.stdout.close()
    proc.wait()
    log_out = "".join(log_lines)

    if proc.returncode == 0 and output_file.exists():
        yield str(output_file), (
            f"100% ✅ Generado con {len(valid_images)} refs y {len(selected_loras)} LoRAs\n\n"
            f"{log_out[-1800:]}"
        )
    else:
        yield None, f"Error (código {proc.returncode}):\n{log_out[-2500:]}"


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
            log = gr.Textbox(label="Log", lines=14, interactive=False)

    btn.click(
        fn=generate,
        inputs=[prompt, images, steps, seed, width, height, frames, cfg, lora_names, lora_strength],
        outputs=[video, log],
    )

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        allowed_paths=["/workspace/outputs"],
    )
