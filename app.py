"""
GLM-OCR on Modal — Serverless OCR with vLLM.

Deploy:  modal deploy app.py
Test:    python test.py --image ./document.png

The endpoint exposes an OpenAI-compatible API at:
  https://<your-workspace>--glm-ocr-serve.modal.run/v1/chat/completions
"""

import subprocess

import modal

MINUTES = 60  # seconds
VLLM_PORT = 8000
MODEL_NAME = "zai-org/GLM-OCR"

app = modal.App("glm-ocr")

# Container image: CUDA 12.4 + vLLM nightly + transformers 5+
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .pip_install(
        "vllm",
        pre=True,
        extra_index_url="https://wheels.vllm.ai/nightly",
    )
    .pip_install("huggingface-hub")
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)

# Persistent volume to cache model weights across cold starts
hf_cache = modal.Volume.from_name("glm-ocr-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("glm-ocr-vllm-cache", create_if_missing=True)


# Pre-download model weights into the volume
@app.function(
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=20 * MINUTES,
)
def download_model():
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_NAME)
    hf_cache.commit()
    print(f"Model {MODEL_NAME} downloaded and cached.")


@app.function(
    image=vllm_image,
    gpu="A10G",  # 24 GB VRAM — plenty for 0.9B model
    scaledown_window=5 * MINUTES,
    timeout=10 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/vllm": vllm_cache,
    },
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--gpu-memory-utilization", "0.95",
        "--max-model-len", "16384",
        "--allowed-local-media-path", "/",
        "--enforce-eager",  # faster cold start, skip CUDA graph compilation
    ]
    print(f"Starting vLLM: {' '.join(cmd)}")
    subprocess.Popen(" ".join(cmd), shell=True)
