"""
GLM-OCR on Modal — Serverless OCR with vLLM.

Deploy:
  modal run app.py::download_model   # one-time model download
  modal run app.py::download_layout_model
  modal deploy app.py                # deploy endpoint

Endpoint URL: https://<workspace>--glm-ocr-serve.modal.run
"""

import os
import shlex
import subprocess
import tempfile
import traceback
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import modal

MINUTES = 60  # seconds
VLLM_PORT = 8000
MODEL_NAME = "zai-org/GLM-OCR"
SERVED_MODEL_NAME = "glm-ocr"
LAYOUT_MODEL_NAME = "PaddlePaddle/PP-DocLayoutV3_safetensors"
PARSER_CONFIG_REMOTE_PATH = "/root/glmocr_config.yaml"
N_GPU = 1
MAX_MODEL_LEN = 16384
GPU_TYPE = "A10G"
FAST_BOOT = False  # True = faster cold start, False = better steady-state throughput
SPECULATIVE_CONFIG = '{"method": "mtp", "num_speculative_tokens": 1}'
DEFAULT_OCR_API_URL = os.environ.get(
    "GLMOCR_OCR_API_URL",
    "https://leo-81300--glm-ocr-serve.modal.run/v1/chat/completions",
)
DIRECT_FALLBACK_PROMPT = (
    "Extract every visible piece of text from this page as faithfully as possible. "
    "Do not omit titles, subtitles, headers, footers, labels, captions, footnotes, "
    "notes, side text, or text near or around tables. Preserve the document structure "
    "and formatting semantics whenever they are visually identifiable: titles and "
    "section headings, subtitles, paragraphs, ordered and unordered lists, bold text, "
    "italic text, code blocks, and table content. Respond in Markdown as much as "
    "possible. Use standard Markdown for headings, paragraphs, lists, emphasis, "
    "strong text, and code blocks whenever Markdown can represent them cleanly. "
    "Use HTML only when Markdown cannot preserve the layout well enough. Render "
    "tables with HTML table tags instead of Markdown tables. Keep text in reading "
    "order and keep nearby labels with the content they belong to. Return only "
    "Markdown and inline HTML with no explanation."
)
PDF_RENDER_DPI = 180
PDF_RENDER_MAX_DIMENSION = 2400

app = modal.App("glm-ocr")

# GLM-OCR's current model card recommends vLLM nightly plus bleeding-edge transformers.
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
        "pip install --no-cache-dir git+https://github.com/huggingface/transformers.git"
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})  # faster model transfers
)

# Persistent volumes — model weights + vLLM compile cache survive restarts
hf_cache = modal.Volume.from_name("glm-ocr-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("glm-ocr-vllm-cache", create_if_missing=True)

parser_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.10.0+cpu",
        "torchvision==0.25.0+cpu",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "transformers==5.3.0",
        "accelerate==1.13.0",
        "sentencepiece==0.2.0",
        "opencv-python-headless>=4.12.0",
    )
    .pip_install(
        "glmocr==0.1.4",
        "fastapi[standard]>=0.115.0",
        "python-multipart>=0.0.12",
        "huggingface-hub",
        "hf-xet",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_file("glmocr_config.yaml", PARSER_CONFIG_REMOTE_PATH, copy=True)
)


def patch_layout_detector() -> None:
    from glmocr.layout.layout_detector import PPDocLayoutDetector
    from transformers import (
        PPDocLayoutV3ForObjectDetection,
        PPDocLayoutV3ImageProcessorFast,
    )

    if getattr(PPDocLayoutDetector.start, "_codex_patched", False):
        return

    def patched_start(self) -> None:
        print("Starting patched PP-DocLayoutV3 loader")
        self._image_processor = PPDocLayoutV3ImageProcessorFast.from_pretrained(
            self.model_dir
        )
        self._model = PPDocLayoutV3ForObjectDetection.from_pretrained(
            self.model_dir,
            low_cpu_mem_usage=False,
        )
        self._model.eval()

        if self._config_device is not None:
            self._device = self._config_device
        elif self.cuda_visible_devices:
            try:
                import torch

                if torch.cuda.is_available():
                    self._device = f"cuda:{self.cuda_visible_devices}"
                else:
                    self._device = "cpu"
            except Exception:
                self._device = "cpu"
        else:
            self._device = "cpu"

        self._model = self._model.to(self._device)
        if self.id2label is None:
            self.id2label = self._model.config.id2label

    patched_start._codex_patched = True
    PPDocLayoutDetector.start = patched_start


def patch_ocr_client() -> None:
    from glmocr.ocr_client import OCRClient

    if getattr(OCRClient.start, "_codex_patched", False):
        return

    def patched_start(self) -> None:
        if self._session is None:
            self._session = self._make_session()

    patched_start._codex_patched = True
    OCRClient.start = patched_start


def patch_page_loader() -> None:
    from glmocr.dataloader.page_loader import PageLoader
    from glmocr.utils.image_utils import (
        PYPDFIUM2_AVAILABLE,
        pdf_to_images_pil,
        pdf_to_images_pil_iter,
    )

    if getattr(PageLoader._load_pdf, "_codex_patched", False):
        return

    def patched_iter_pdf(self, file_path: str):
        if not PYPDFIUM2_AVAILABLE:
            raise RuntimeError(
                "PDF support requires pypdfium2. Install: pip install pypdfium2"
            )
        end_page = self._compute_end_page()
        for image in pdf_to_images_pil_iter(
            file_path,
            dpi=getattr(self, "pdf_dpi", PDF_RENDER_DPI),
            max_width_or_height=PDF_RENDER_MAX_DIMENSION,
            start_page_id=0,
            end_page_id=end_page,
        ):
            yield image

    def patched_load_pdf(self, file_path: str):
        if not PYPDFIUM2_AVAILABLE:
            raise RuntimeError(
                "PDF support requires pypdfium2. Install: pip install pypdfium2"
            )
        end_page = self._compute_end_page()
        return pdf_to_images_pil(
            file_path,
            dpi=getattr(self, "pdf_dpi", PDF_RENDER_DPI),
            max_width_or_height=PDF_RENDER_MAX_DIMENSION,
            start_page_id=0,
            end_page_id=end_page,
        )

    patched_iter_pdf._codex_patched = True
    patched_load_pdf._codex_patched = True
    PageLoader._iter_pdf = patched_iter_pdf
    PageLoader._load_pdf = patched_load_pdf


def tune_direct_parser(parser) -> None:
    page_loader = parser.page_loader
    page_loader.default_prompt = DIRECT_FALLBACK_PROMPT
    page_loader.pdf_dpi = PDF_RENDER_DPI


def download_source_to_temp(source: str) -> str:
    parsed = urlparse(source)
    suffix = Path(parsed.path).suffix or ".bin"
    with urlopen(source) as response, tempfile.NamedTemporaryFile(
        delete=False, suffix=suffix
    ) as handle:
        handle.write(response.read())
        return handle.name


def materialize_sources(images: str | list[str]) -> tuple[str | list[str], list[str]]:
    created_files: list[str] = []

    def materialize_one(source: str) -> str:
        if source.startswith(("http://", "https://")):
            tmp_path = download_source_to_temp(source)
            created_files.append(tmp_path)
            return tmp_path
        return source

    if isinstance(images, str):
        return materialize_one(images), created_files

    return [materialize_one(item) for item in images], created_files


@app.function(
    image=vllm_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=20 * MINUTES,
)
def download_model():
    """Pre-download model weights into the shared cache volume."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL_NAME)
    hf_cache.commit()
    print(f"Model {MODEL_NAME} downloaded and cached.")


@app.function(
    image=parser_image,
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=20 * MINUTES,
)
def download_layout_model():
    """Pre-download the layout model used by glmocr's PDF pipeline."""
    from huggingface_hub import snapshot_download

    snapshot_download(LAYOUT_MODEL_NAME)
    hf_cache.commit()
    print(f"Layout model {LAYOUT_MODEL_NAME} downloaded and cached.")


@app.function(
    image=parser_image,
    cpu=4,
    memory=8192,
    timeout=20 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache},
    env={
        "GLMOCR_MODE": "selfhosted",
        "GLMOCR_ENABLE_LAYOUT": "true",
        "GLMOCR_OCR_API_URL": DEFAULT_OCR_API_URL,
        "GLMOCR_OCR_MODEL": SERVED_MODEL_NAME,
        "GLMOCR_LAYOUT_DEVICE": "cpu",
    },
)
def debug_parse(input_path: str):
    from glmocr.config import load_config
    from glmocr.pipeline import Pipeline
    from glmocr.utils.image_utils import crop_image_region

    try:
        patch_layout_detector()
        patch_ocr_client()
        patch_page_loader()
        config = load_config(
            PARSER_CONFIG_REMOTE_PATH,
            mode="selfhosted",
            layout_device="cpu",
        )
        pipeline = Pipeline(config.pipeline)
        print("loaded_config")
        pipeline.start()
        print("pipeline_started")
        materialized_input, created_files = materialize_sources(input_path)
        try:
            pages, unit_indices = pipeline.page_loader.load_pages_with_unit_indices(
                [materialized_input]
            )
            print({"pages": len(pages), "unit_indices": unit_indices})
            layout_results = pipeline.layout_detector.process(
                pages,
                save_visualization=False,
                visualization_output_dir=None,
                global_start_idx=0,
            )
            print(
                {
                    "layout_pages": len(layout_results),
                    "regions_per_page": [len(page) for page in layout_results],
                }
            )
            if pages and layout_results and layout_results[0]:
                sample_region = layout_results[0][0]
                print({"sample_region": sample_region})
                cropped = crop_image_region(
                    pages[0],
                    sample_region["bbox_2d"],
                    sample_region["polygon"],
                )
                print({"sample_crop_size": cropped.size})
            print("debug_parse_ok")
        finally:
            for created_file in created_files:
                Path(created_file).unlink(missing_ok=True)
            pipeline.stop()
    except Exception:
        print(traceback.format_exc())
        raise


@app.function(
    image=vllm_image,
    gpu=GPU_TYPE,  # 24 GB VRAM is enough for this 0.9B vision model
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
        "--uvicorn-log-level=info",
        "--host", "0.0.0.0",
        "--port", str(VLLM_PORT),
        "--gpu-memory-utilization", "0.95",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--allowed-local-media-path", "/",
        "--served-model-name", SERVED_MODEL_NAME,
        "--tensor-parallel-size", str(N_GPU),
    ]

    if SPECULATIVE_CONFIG:
        cmd += ["--speculative-config", SPECULATIVE_CONFIG]

    # enforce-eager skips graph capture for faster cold starts.
    cmd += ["--enforce-eager" if FAST_BOOT else "--no-enforce-eager"]

    print(f"Starting vLLM: {shlex.join(cmd)}")
    subprocess.Popen(cmd)


@app.function(
    image=parser_image,
    cpu=4,
    memory=8192,
    scaledown_window=5 * MINUTES,
    timeout=20 * MINUTES,
    volumes={"/root/.cache/huggingface": hf_cache},
    env={
        "GLMOCR_MODE": "selfhosted",
        "GLMOCR_ENABLE_LAYOUT": "true",
        "GLMOCR_OCR_API_URL": DEFAULT_OCR_API_URL,
        "GLMOCR_OCR_MODEL": SERVED_MODEL_NAME,
        "GLMOCR_LAYOUT_DEVICE": "cpu",
    },
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def parse_api():
    import re
    from typing import Any

    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from pydantic import BaseModel

    from glmocr.config import load_config
    from glmocr.pipeline import Pipeline

    web_app = FastAPI(title="GLM-OCR PDF API")
    direct_parser_client: Pipeline | None = None

    class ParseRequest(BaseModel):
        images: str | list[str]
        save_layout_visualization: bool = False

    class UrlParseRequest(BaseModel):
        url: str

    def serialize_result(result: Any) -> Any:
        if isinstance(result, list):
            return [serialize_result(item) for item in result]
        return {
            "markdown": result.markdown_result,
            "json_result": result.json_result,
        }

    def build_request_data(source: str | list[str]) -> dict[str, Any]:
        sources = [source] if isinstance(source, str) else source
        messages = [{"role": "user", "content": []}]
        for item in sources:
            if item.startswith(("http://", "https://", "data:", "file://")):
                url = item
            else:
                url = f"file://{Path(item).absolute()}"
            messages[0]["content"].append(
                {"type": "image_url", "image_url": {"url": url}}
            )
        return {"messages": messages}

    def run_pipeline(
        pipeline: Pipeline,
        source: str | list[str],
        save_layout_visualization: bool = False,
    ) -> Any:
        request_data = build_request_data(source)
        results = list(
            pipeline.process(
                request_data,
                save_layout_visualization=save_layout_visualization,
                layout_vis_output_dir=None,
            )
        )
        return results[0] if len(results) == 1 else results

    def get_direct_parser() -> Pipeline:
        nonlocal direct_parser_client
        if direct_parser_client is None:
            patch_ocr_client()
            patch_page_loader()
            config = load_config(
                PARSER_CONFIG_REMOTE_PATH,
                mode="selfhosted",
            )
            config.pipeline.enable_layout = False
            direct_parser_client = Pipeline(config.pipeline)
            direct_parser_client.start()
            tune_direct_parser(direct_parser_client)
        return direct_parser_client

    def parse_with_fallback(
        source: str | list[str],
        save_layout_visualization: bool = False,
    ) -> tuple[Any, str]:
        result = run_pipeline(
            get_direct_parser(),
            source,
            save_layout_visualization=save_layout_visualization,
        )
        return result, "direct"

    @web_app.on_event("shutdown")
    def shutdown() -> None:
        nonlocal direct_parser_client
        if direct_parser_client is not None:
            direct_parser_client.stop()
            direct_parser_client = None

    @web_app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "ocr_api_url": os.environ["GLMOCR_OCR_API_URL"],
            "layout_model": LAYOUT_MODEL_NAME,
        }

    @web_app.post("/parse")
    async def parse_file(
        file: UploadFile = File(...),
        save_layout_visualization: bool = Form(False),
    ) -> dict:
        suffix = Path(file.filename or "document.bin").suffix or ".bin"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
            tmp_path = Path(handle.name)
            handle.write(await file.read())

        try:
            result, mode_used = parse_with_fallback(
                str(tmp_path),
                save_layout_visualization=save_layout_visualization,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        return {
            "filename": file.filename,
            "mode_used": mode_used,
            "markdown": result.markdown_result,
            "json_result": result.json_result,
        }

    @web_app.post("/parse-url")
    def parse_url(payload: UrlParseRequest) -> dict:
        materialized_input, created_files = materialize_sources(payload.url)
        try:
            result, mode_used = parse_with_fallback(
                materialized_input,
                save_layout_visualization=False,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            for created_file in created_files:
                Path(created_file).unlink(missing_ok=True)

        return {
            "source_url": payload.url,
            "mode_used": mode_used,
            "markdown": result.markdown_result,
            "json_result": result.json_result,
        }

    @web_app.post("/glmocr/parse")
    def official_parse(payload: ParseRequest) -> dict:
        materialized_images, created_files = materialize_sources(payload.images)
        try:
            result, mode_used = parse_with_fallback(
                materialized_images,
                save_layout_visualization=payload.save_layout_visualization,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            for created_file in created_files:
                Path(created_file).unlink(missing_ok=True)

        return {
            "images": payload.images,
            "mode_used": mode_used,
            "result": serialize_result(result),
        }

    return web_app
