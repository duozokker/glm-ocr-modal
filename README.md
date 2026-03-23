# GLM-OCR on Modal

Deploy [GLM-OCR](https://github.com/zai-org/GLM-OCR) (0.9B) as a serverless OCR endpoint on [Modal](https://modal.com). OpenAI-compatible API, auto-scaling, ~2s cold starts.

## Setup

```bash
pip install modal
modal setup   # opens browser for auth
```

## Deploy

```bash
# Download model weights (one-time, ~2 min)
modal run app.py::download_model

# Deploy the endpoint
modal deploy app.py
```

This gives you a URL like: `https://<workspace>--glm-ocr-serve.modal.run`

## Usage

```bash
# Test with the included script
pip install requests
python test.py --url https://<workspace>--glm-ocr-serve.modal.run --image ./document.png

# Or cURL directly
curl https://<workspace>--glm-ocr-serve.modal.run/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "zai-org/GLM-OCR",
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

## OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(
    base_url="https://<workspace>--glm-ocr-serve.modal.run/v1",
    api_key="not-needed",
)

response = client.chat.completions.create(
    model="zai-org/GLM-OCR",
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

## Cost

Modal charges per-second GPU time. A10G (24 GB) costs ~$0.000361/s.

| Volume | Est. Cost |
|--------|-----------|
| 1,000 pages | ~$0.54 |
| 10,000 pages | ~$5.40 |

$30/month free credits included.

## License

MIT
