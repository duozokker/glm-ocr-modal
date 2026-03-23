#!/usr/bin/env python3
"""
Test GLM-OCR on Modal.

Usage:
  python test.py --image ./document.png
  python test.py --image https://example.com/doc.png --prompt table
  python test.py --url https://<workspace>--glm-ocr-serve.modal.run

Environment:
  MODAL_OCR_URL - Your Modal endpoint URL (or pass --url)
"""

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path

try:
    import requests
except ImportError:
    print("pip install requests")
    sys.exit(1)

PROMPT_SHORTCUTS = {
    "text": "Text Recognition:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
}
DEFAULT_MODEL = "glm-ocr"


def image_to_data_url(path: str) -> str:
    p = Path(path)
    if not p.exists():
        print(f"File not found: {path}")
        sys.exit(1)
    mime = {
        ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".webp": "image/webp", ".bmp": "image/bmp",
    }.get(p.suffix.lower(), "image/png")
    data = base64.b64encode(p.read_bytes()).decode()
    return f"data:{mime};base64,{data}"


def main():
    parser = argparse.ArgumentParser(description="Test GLM-OCR on Modal")
    parser.add_argument("--image", required=True, help="Image path or URL")
    parser.add_argument("--prompt", default="text", help="text, formula, table, or custom")
    parser.add_argument("--url", default=os.getenv("MODAL_OCR_URL"), help="Modal endpoint URL")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Served model name")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--output", help="Optional path to save the OCR result as Markdown")
    args = parser.parse_args()

    if not args.url:
        print("Error: --url or MODAL_OCR_URL required")
        print("Get it from: modal deploy app.py")
        sys.exit(1)

    prompt = PROMPT_SHORTCUTS.get(args.prompt.lower(), args.prompt)

    if args.image.startswith(("http://", "https://", "data:")):
        image_url = args.image
    else:
        image_url = image_to_data_url(args.image)

    url = f"{args.url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "temperature": 0.01,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": prompt},
            ],
        }],
    }

    print(f"Image:  {args.image}")
    print(f"Prompt: {prompt}")
    print(f"Model:  {args.model}")
    print(f"URL:    {url}")
    print()

    start = time.time()
    resp = requests.post(url, json=payload, timeout=300)
    elapsed = time.time() - start

    if resp.status_code != 200:
        print(f"HTTP {resp.status_code}: {resp.text[:500]}")
        sys.exit(1)

    result = resp.json()
    choices = result.get("choices", [])
    usage = result.get("usage", {})

    print(f"Time:   {elapsed:.2f}s")
    print(f"Tokens: {usage.get('completion_tokens', '?')} out, {usage.get('prompt_tokens', '?')} in")
    print(f"{'='*60}")
    if choices:
        content = choices[0]["message"]["content"]
        print(content)
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(content, encoding="utf-8")
            print()
            print(f"Saved Markdown to: {output_path}")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
