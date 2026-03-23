#!/usr/bin/env python3
"""
Parse complex documents with the official GLM-OCR pipeline.

Examples:
  GLMOCR_OCR_API_URL=https://<workspace>--glm-ocr-serve.modal.run/v1/chat/completions \
    .venv/bin/python parse_pdf.py /path/to/file.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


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
        self._device = self._config_device or "cpu"
        self._model = self._model.to(self._device)
        if self.id2label is None:
            self.id2label = self._model.config.id2label

    patched_start._codex_patched = True
    PPDocLayoutDetector.start = patched_start


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse PDFs/images with GLM-OCR SDK")
    parser.add_argument("input", help="PDF or image path")
    parser.add_argument(
        "--config",
        default="glmocr_config.yaml",
        help="Path to the GLM-OCR config file",
    )
    parser.add_argument(
        "--output-dir",
        default="output/sdk",
        help="Directory for Markdown/JSON outputs",
    )
    parser.add_argument(
        "--layout-device",
        default=os.getenv("GLMOCR_LAYOUT_DEVICE", "cpu"),
        help='Layout model device, e.g. "cpu" or "cuda:0"',
    )
    args = parser.parse_args()

    try:
        from glmocr import GlmOcr
    except ImportError:
        print('Missing dependency: install with `.venv/bin/pip install "glmocr[selfhosted]==0.1.4"`')
        return 1

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input not found: {input_path}")
        return 1

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        return 1

    if not os.getenv("GLMOCR_OCR_API_URL"):
        print("GLMOCR_OCR_API_URL is required")
        return 1

    patch_layout_detector()

    with GlmOcr(
        config_path=str(config_path),
        mode="selfhosted",
        layout_device=args.layout_device,
    ) as parser_client:
        result = parser_client.parse(str(input_path), save_layout_visualization=False)

    output_dir = Path(args.output_dir)
    result.save(output_dir=output_dir, save_layout_visualization=False)

    stem = input_path.stem
    print(json.dumps(
        {
            "input": str(input_path),
            "markdown_path": str((output_dir / stem / f"{stem}.md").resolve()),
            "json_path": str((output_dir / stem / f"{stem}.json").resolve()),
            "markdown_preview": (result.markdown_result or "")[:1000],
        },
        ensure_ascii=False,
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
