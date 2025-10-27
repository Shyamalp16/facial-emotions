import io
import os
from typing import List

import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, CLIPVisionModel
try:
	from safetensors.torch import load_file as safe_load_file
except Exception:  # noqa: BLE001
	safe_load_file = None  # Fallback to torch.load for .bin


def get_device() -> torch.device:
	if torch.cuda.is_available():
		return torch.device("cuda")
	if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
		return torch.device("mps")
	return torch.device("cpu")


EMOTION_LABELS: List[str] = [
	"angry",
	"disgust",
	"fear",
	"happy",
	"sad",
	"surprise",
	"neutral",
]

# Slightly more descriptive natural language prompts for CLIP
EMOTION_PROMPTS: List[str] = [
	f"a face showing {label} emotion" for label in EMOTION_LABELS
]


class EmotionModel:
	def __init__(self) -> None:
		self.device = get_device()
		# Load CLIP base model and processor (prefer offline/local cache)
		base_dir = os.environ.get("CLIP_BASE_DIR")
		try:
			if base_dir and os.path.isdir(base_dir):
				self.processor = CLIPProcessor.from_pretrained(base_dir, local_files_only=True)
				self.clip_model = CLIPModel.from_pretrained(base_dir, local_files_only=True)
			else:
				# Try local cache first (no internet). If missing, raise and instruct user.
				self.processor = CLIPProcessor.from_pretrained(
					"openai/clip-vit-base-patch16", local_files_only=True
				)
				self.clip_model = CLIPModel.from_pretrained(
					"openai/clip-vit-base-patch16", local_files_only=True
				)
		except Exception as e:  # noqa: BLE001
			raise RuntimeError(
				"Base CLIP weights not found locally. Download with:\n"
				"  huggingface-cli download openai/clip-vit-base-patch16 --local-dir clip_base --local-dir-use-symlinks False\n"
				"Then set CLIP_BASE_DIR to that folder."
			) from e

		# Load the fine-tuned vision encoder weights from local files
		self._load_finetuned_vision()

		self.clip_model.eval()
		self.clip_model.to(self.device)

	@torch.inference_mode()
	def predict(self, image: Image.Image) -> dict:
		# Prepare inputs for CLIP
		inputs = self.processor(text=EMOTION_PROMPTS, images=image, return_tensors="pt", padding=True)
		inputs = {k: v.to(self.device) for k, v in inputs.items()}

		outputs = self.clip_model(**inputs)
		logits_per_image = outputs.logits_per_image  # (1, num_labels)
		probs = logits_per_image.softmax(dim=1).squeeze(0).detach().cpu()

		# Format response
		probabilities = [float(p) for p in probs]
		pairs = list(zip(EMOTION_LABELS, probabilities))
		pairs.sort(key=lambda x: x[1], reverse=True)
		pred_label, pred_score = pairs[0]

		return {
			"label": pred_label,
			"score": pred_score,
			"probabilities": {label: float(score) for label, score in pairs},
		}

	def _load_finetuned_vision(self) -> None:
		# Prefer reading raw weights to normalize potential prefixes like 'vision_model.'
		weights_path = None
		for fname in ("model.safetensors", "pytorch_model.bin"):
			p = os.path.join(".", fname)
			if os.path.isfile(p):
				weights_path = p
				break

		state_dict = None
		if weights_path and weights_path.endswith(".safetensors"):
			if safe_load_file is None:
				raise RuntimeError("Please install safetensors or use a .bin weights file.")
			state_dict = safe_load_file(weights_path)
		elif weights_path and weights_path.endswith(".bin"):
			state_dict = torch.load(weights_path, map_location="cpu")
		else:
			# Fallback: attempt to load as a proper CLIPVisionModel repo; may work if keys are already normalized
			vision_model = CLIPVisionModel.from_pretrained(".", local_files_only=True)
			state_dict = vision_model.state_dict()

		# Normalize keys by stripping common prefixes
		normalized_sd = {}
		for k, v in state_dict.items():
			if k.startswith("vision_model."):
				normalized_sd[k[len("vision_model."):]] = v
			elif k.startswith("model.vision_model."):
				normalized_sd[k[len("model.vision_model."):]] = v
			else:
				normalized_sd[k] = v

		# Load non-strict to be resilient to minor head differences
		self.clip_model.vision_model.load_state_dict(normalized_sd, strict=False)


app = FastAPI()

# Allow local dev from a file or same-origin
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

MODEL = EmotionModel()


@app.get("/", response_class=HTMLResponse)
def index_page() -> HTMLResponse:
	# Serve the static index.html
	try:
		with open(os.path.join("static", "index.html"), "r", encoding="utf-8") as f:
			return HTMLResponse(content=f.read(), status_code=200)
	except FileNotFoundError:
		return HTMLResponse(
			content="<h1>Upload</h1><p>static/index.html not found.</p>", status_code=200
		)


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict:
	if file.content_type is None or not file.content_type.startswith("image/"):
		raise HTTPException(status_code=400, detail="Please upload an image file.")
	try:
		image_bytes = file.file.read()
		image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
	except Exception as e:  # noqa: BLE001
		raise HTTPException(status_code=400, detail=f"Failed to read image: {e}")

	result = MODEL.predict(image)
	return result


# Optionally mount static directory (assets, if any)
if os.path.isdir("static"):
	app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
	import uvicorn

	uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)


