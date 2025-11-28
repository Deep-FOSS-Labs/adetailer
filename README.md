# ADetailer (Standalone)

Standalone face/hand/body detection and masking for Stable Diffusion pipelines. This is a fork of [Bingsu/adetailer](https://github.com/Bing-su/adetailer) modified for use outside of the A1111 WebUI.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
from stable_diffusion_cpp import StableDiffusion
from adetailer_pipeline import ADetailer, ADetailerConfig, DetectionModel

# Initialize
sd = StableDiffusion(model_path="model.safetensors", vae_decode_only=False)
ad = ADetailer(models_path="./models")

# Generate image
images = sd.generate_image(prompt="a woman smiling, portrait")

# Enhance faces
enhanced = ad.process(images[0], sd, [
    ADetailerConfig(model=DetectionModel.FACE_YOLOV8N, denoising_strength=0.4)
])

enhanced[0].save("output.png")
```

## Multi-Pass Enhancement

Enhance faces, then hands, then bodies in separate passes:

```python
enhanced = ad.process(images[0], sd, [
    ADetailerConfig(model=DetectionModel.FACE_YOLOV8N, denoising_strength=0.4),
    ADetailerConfig(model=DetectionModel.HAND_YOLOV8N, denoising_strength=0.35),
    ADetailerConfig(model=DetectionModel.PERSON_YOLOV8N_SEG, denoising_strength=0.3),
])
```

## Detection Only (CLI)

Run detection and save masks to disk for use with other inpainting frameworks:

```bash
python main.py photo.png --model face_yolov8n.pt --output ./masks/
```

Output:
```
./masks/
├── mask_0.png          # Binary mask for first face
├── mask_1.png          # Binary mask for second face
├── preview.png         # Image with bounding boxes
└── detections.json     # Metadata (bboxes, confidences)
```

## Configuration Options

```python
ADetailerConfig(
    # Detection
    model=DetectionModel.FACE_YOLOV8N,  # Detection model
    confidence=0.3,                      # Detection threshold
    model_classes="",                    # For YOLO World models
    
    # Mask preprocessing
    mask_min_ratio=0.0,                  # Min mask area ratio
    mask_max_ratio=1.0,                  # Max mask area ratio  
    mask_k_largest=0,                    # Keep only k largest (0=all)
    dilate_erode=4,                      # Expand (positive) or shrink (negative)
    x_offset=0,                          # Horizontal offset
    y_offset=0,                          # Vertical offset
    
    # Inpainting
    denoising_strength=0.4,              # How much to change
    mask_blur=4,                         # Blur mask edges
    prompt="",                           # Override prompt
    negative_prompt="",                  # Override negative
    
    # Optional overrides
    steps=None,                          # Override sampling steps
    cfg_scale=None,                      # Override CFG
    seed=-1,                             # -1 for random
)
```

## Available Models

| Model | Target | Description |
|-------|--------|-------------|
| `FACE_YOLOV8N` | Face | Fast, lightweight |
| `FACE_YOLOV8S` | Face | More accurate |
| `HAND_YOLOV8N` | Hands | Hand detection |
| `PERSON_YOLOV8N_SEG` | Person | Full body segmentation |
| `PERSON_YOLOV8S_SEG` | Person | More accurate segmentation |
| `MEDIAPIPE_FACE_FULL` | Face | MediaPipe (realistic faces) |
| `MEDIAPIPE_FACE_SHORT` | Face | MediaPipe short range |
| `MEDIAPIPE_FACE_MESH` | Face | MediaPipe mesh |

Models are automatically downloaded from [Bingsu/adetailer](https://huggingface.co/Bingsu/adetailer) on first use.

## How It Works

1. **Detect** - YOLO/MediaPipe finds faces/hands/bodies and creates masks
2. **Preprocess** - Masks are filtered, dilated, and sorted
3. **Inpaint** - Each mask region is inpainted using img2img

## License

AGPL-3.0 (inherited from ultralytics)
