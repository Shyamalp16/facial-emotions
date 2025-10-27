## Simple Web App

This repo now includes a tiny FastAPI app that uses your fine-tuned CLIP vision encoder to do zero-shot emotion classification on uploaded images.

### Quickstart

1) Create and activate a Python 3.10+ environment

2) Install deps:

```
pip install -r requirements.txt
```

3) Run the server:

```
python main.py
```

4) Open the UI:

- Visit `http://localhost:8000/`
- Upload an image or use your camera

### Files

- `main.py`: FastAPI server. Loads `openai/clip-vit-base-patch16` and replaces the vision encoder with weights from `model.safetensors`/`config.json` in the repo.
- `static/index.html`: Minimal single-page UI to upload an image and display predictions.
- `requirements.txt`: Python dependencies.
- `config.json`, `model.safetensors`: Fine-tuned CLIP vision encoder (local weights).

### Notes

- Inference uses zero-shot text prompts: "a face showing angry/disgust/fear/happy/sad/surprise/neutral emotion".
- CUDA or Apple MPS will be used if available; otherwise CPU.
- If you see model load errors, ensure `config.json` and `model.safetensors` are in the working directory.

### Offline setup (no internet on server)

The app needs the base CLIP model once (both text and vision) in addition to your fine‑tuned vision weights. Download it on any machine with internet and copy it over.

1) Install the CLI:

```
pip install -U "huggingface_hub[cli]" transformers
```

2) Download base CLIP locally:

```
huggingface-cli download openai/clip-vit-base-patch16 \
  --local-dir clip_base \
  --local-dir-use-symlinks False
```

3) Move `clip_base/` to this project (same folder as `main.py`). Or keep it elsewhere and set an env var:

```
# Windows PowerShell example
$env:CLIP_BASE_DIR = "C:\\path\\to\\clip_base"
python main.py
```

If `CLIP_BASE_DIR` is set, the server loads from that folder. Otherwise it tries the local cache only (no internet).
