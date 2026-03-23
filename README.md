# GLM-OCR on Modal

Deploy [GLM-OCR](https://github.com/zai-org/GLM-OCR) as a serverless OCR API on [Modal](https://modal.com).

This repo exposes two layers:

- a GPU-backed vLLM OCR endpoint for raw image OCR
- a CPU-backed parser API for images and PDFs that runs a simpler direct OCR pipeline on top of that endpoint

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
modal setup   # opens browser for auth
```

What this repo follows from the upstream docs:

- GLM-OCR model card on Hugging Face currently recommends `vllm` nightly plus bleeding-edge `transformers`
- the vLLM recipe for GLM-OCR uses MTP speculative decoding
- the model is public, so `HF_TOKEN` is not required for basic deployment
- vLLM exposes the model id as `glm-ocr` on `/v1/models`, even though the root model is `zai-org/GLM-OCR`

## Deploy

```bash
# One-time cache warmup for model weights
modal run app.py::download_model

# Deploy the endpoint
modal deploy app.py
```

This gives you two URLs:

- `https://<workspace>--glm-ocr-serve.modal.run`
- `https://<workspace>--glm-ocr-parse-api.modal.run`

## Usage

```bash
# Raw image OCR against vLLM
python test.py --url https://<workspace>--glm-ocr-serve.modal.run --image ./document.png

# Save the OCR output as Markdown
python test.py --url https://<workspace>--glm-ocr-serve.modal.run \
  --image ./document.png \
  --output ./output/result.md

# Or cURL directly
curl https://<workspace>--glm-ocr-serve.modal.run/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "glm-ocr",
    "max_tokens": 4096,
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/doc.png"}},
        {"type": "text", "text": "Text Recognition:"}
      ]
    }]
  }'
```

### Parser API

```bash
# Official-style JSON endpoint for image URLs
curl https://<workspace>--glm-ocr-parse-api.modal.run/glmocr/parse \
  -H "Content-Type: application/json" \
  -d '{
    "images": "https://example.com/document.png"
  }'

# Upload an image or PDF directly
curl https://<workspace>--glm-ocr-parse-api.modal.run/parse \
  -F 'file=@./document.pdf;type=application/pdf'
```

Parser responses include `mode_used` and currently return `direct`.

## OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<workspace>--glm-ocr-serve.modal.run/v1",
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="glm-ocr",
    max_tokens=4096,
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/doc.png"}},
            {"type": "text", "text": "Text Recognition:"},
        ],
    }],
)
print(response.choices[0].message.content)
```

## Supported Prompts

| Prompt | Description |
|--------|-------------|
| `Text Recognition:` | Raw text extraction |
| `Formula Recognition:` | Math formulas |
| `Table Recognition:` | Table structures |
| `{"field": ""}` (JSON) | Structured extraction |

For information extraction, the upstream model docs require the output schema to be supplied as strict JSON in the prompt.

## Notes

- The GPU service follows the current vLLM GLM-OCR recipe: vLLM nightly, `transformers` from GitHub, and MTP enabled.
- The parser API intentionally uses a simpler whole-page OCR path for stability on Modal, with a stronger document prompt and controlled PDF rendering.
- PDF rendering is tuned to moderate page sizes to keep latency and cost down while preserving small text quality.
- Remote `http(s)` image/PDF URLs are materialized to temp files because `glmocr` 0.1.4 does not reliably accept remote URLs directly in self-hosted mode.

## Cost

Modal charges per-second GPU time. A10G (24 GB) costs ~$0.000361/s.

| Volume | Est. Cost |
|--------|-----------|
| 1,000 pages | ~$0.54 |
| 10,000 pages | ~$5.40 |

$30/month free credits included.

## License

MIT
