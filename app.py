"""
GLM-OCR on Modal — Serverless OCR with vLLM.

Deploy:
  modal run app.py::download_model   # one-time model download
  modal deploy app.py                # deploy endpoint

Endpoint URL: https://<workspace>--glm-ocr-serve.modal.run
"""

import subprocess

import modal

MINUTES = 60  # seconds
VLLM_PORT = 8000
MODEL_NAME = "zai-org/GLM-OCR"
N_GPU = 1
FAST_BOOT = True  # True = faster cold start (skip CUDA graphs), False = faster inference

app = modal.App("glm-ocr")

# Image: CUDA 12.4 + vLLM nightly + transformers 5+
# Using apt_install for git, HF_XET for fast downloads
vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .apt_install("git")
    .pip_install(
        "vllm",
        pre=True,
        extra_index_url="https://wheels.vllm.ai/nightly",
    )
    .pip_install(
        "huggingface-hub",
        "hf-xet",
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})  # faster model transfers
)

# Persistent volumes — model weights + vLLM compile cache survive restarts
hf_cache = modal.Volume.from_name("glm-ocr-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("glm-ocr-vllm-cache", create_if_missing=True)


@app.function(
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
    timeout=20 * MINUTES,
)
def download_model():
    """Pre-download model weights into the volume (run once)."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_NAME)
    hf_cache.commit()
    print(f"Model {MODEL_NAME} downloaded and cached.")


@app.function(
    image=vllm_image,
    gpu="A10G",  # 24 GB VRAM — plenty for 0.9B model
    scaledown_window=5 * MINUTES,
    timeout=10 * MINUTES,
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
    volumes={
        "/root/.cache/huggingface": hf_cache,
        "/root/.cache/vllm": vllm_cache,
    },
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=VLLM_PORT, startup_timeout=10 * MINUTES)
def serve():
    cmd = [
        "vllm", "serve",
        "--uvicorn-log-level=info",
        MODEL_NAME,
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--gpu-memory-utilization", "0.95",
        "--max-model-len", "16384",
        "--allowed-local-media-path", "/",
        "--tensor-parallel-size", str(N_GPU),
    ]

    # enforce-eager = skip CUDA graph compilation = faster cold start
    # no-enforce-eager = compile graphs = faster inference but slower start
    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

    print(f"Starting vLLM: {' '.join(cmd)}")
    subprocess.Popen(" ".join(cmd), shell=True)
