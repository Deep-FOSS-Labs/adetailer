"""
Model management for ADetailer standalone pipeline.

Handles model enumeration, downloading, and path resolution.
Downloads models from HuggingFace using simple HTTP requests (no huggingface_hub dependency).
"""

from __future__ import annotations
from typing import Dict, Callable, List, Optional
from PIL import Image
import logging
import urllib.request
import urllib.error
from enum import Enum
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
from adetailer.core import PredictOutput

logger: logging.Logger = logging.getLogger(__name__)


class DetectionModel(Enum):
    """Available detection models for ADetailer."""
    
    # Face detection models
    FACE_YOLOV8N = "face_yolov8n.pt"
    FACE_YOLOV8S = "face_yolov8s.pt"
    
    # Hand detection
    HAND_YOLOV8N = "hand_yolov8n.pt"
    
    # Person segmentation
    PERSON_YOLOV8N_SEG = "person_yolov8n-seg.pt"
    PERSON_YOLOV8S_SEG = "person_yolov8s-seg.pt"
    
    # YOLO World (open vocabulary detection)
    YOLOV8X_WORLD = "yolov8x-worldv2.pt"
    
    # MediaPipe models (built into mediapipe package, no download needed)
    MEDIAPIPE_FACE_FULL = "mediapipe_face_full"
    MEDIAPIPE_FACE_SHORT = "mediapipe_face_short"
    MEDIAPIPE_FACE_MESH = "mediapipe_face_mesh"
    MEDIAPIPE_FACE_MESH_EYES_ONLY = "mediapipe_face_mesh_eyes_only"
    
    def is_mediapipe(self) -> bool:
        """Check if this is a MediaPipe model (no download required)."""
        return self.value.startswith("mediapipe_")
    
    @property
    def filename(self) -> str:
        """Get the filename for this model."""
        return self.value
    
    @property
    def download_url(self) -> Optional[str]:
        """Get the download URL for this model."""
        if self.is_mediapipe():
            return None  # No download needed
        
        if "-world" in self.value:
            repo = "Bingsu/yolo-world-mirror"
        else:
            repo = "Bingsu/adetailer"
        
        return f"https://huggingface.co/{repo}/resolve/main/{self.value}"



class ModelManager:
    """
    Manages detection model downloads and paths.
    
    Downloads models from HuggingFace on-demand using simple HTTP requests.
    """
    
    def __init__(self, models_path: str = 'models') -> None:
        """
        Initialize the model manager.
        
        Args:
            models_path: Directory to store/load models. 
                        Defaults to "./models" in current directory.
        """
        self.models_path = Path(models_path)

        # Create directory if it doesn't exist
        self.models_path.mkdir(parents=True, exist_ok=True)
        logger.debug("Model directory: %s", self.models_path.absolute())
        self.ensure_all_models()
    

    def _download_file(
        self,
        *,
        url: str,
        destination: Path,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        """
        Download a file using urllib (no external dependencies).
        
        Args:
            url: URL to download from
            destination: Local path to save to
            progress_callback: Optional callback(bytes_downloaded, total_bytes)
        """
        # Create parent directories
        destination.parent.mkdir(parents=True, exist_ok=True)
        
        # Create request with user agent (HuggingFace may block default urllib agent)
        request: urllib.request.Request = urllib.request.Request(
            url,
            headers={"User-Agent": "adetailer-standalone/1.0"}
        )
        
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                total_size: int = int(response.headers.get("Content-Length", 0))
                downloaded: int = 0
                chunk_size: int = 8192
                
                with open(destination, "wb") as f:
                    while True:
                        chunk: bytes = response.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        
                        if progress_callback is not None and total_size > 0:
                            progress_callback(downloaded, total_size)
                
                logger.debug(
                    "Downloaded %d bytes to %s",
                    downloaded,
                    destination
                )
                
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP error {e.code}: {e.reason}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"URL error: {e.reason}") from e
        
    def model_path(self, model: DetectionModel) -> Path:
        """
        Get the local path for a given model.
        
        Args:
            model: DetectionModel enum
        Returns:
            Path to the model file
        """
        return self.models_path / model.filename

    def ensure_all_models(self) -> None:
        """
        Ensure all models are downloaded.
            
        Returns:
            Dict mapping model enum to path
        """
        def show_progress(downloaded: int, total: int) -> None:
            percent: float = (downloaded / total) * 100
            bar_length: int = 40
            filled: int = int(bar_length * downloaded / total)
            bar: str = "=" * filled + "-" * (bar_length - filled)
            logger.info(f"\r[{bar}] {percent:.1f}% ({downloaded}/{total} bytes)", end="", flush=True)
            
        for model in DetectionModel:
            if model.is_mediapipe():
                continue
            model_path: Path = self.model_path(model)
            if not model_path.exists() or model_path.stat().st_size == 0:
                # self.download_model(model, progress_callback=show_progress)
                try:
                    self._download_file(url = model.download_url, destination=model_path, progress_callback=show_progress)
                    logger.info("Downloaded %s to %s", model.value, model_path)
                except Exception as e:
                    # Clean up partial download
                    if model_path.exists():
                        model_path.unlink()
                    raise RuntimeError(f"Failed to download {model.value}: {e}") from e
        return


@dataclass
class ADetailerConfig:
    """
    Arguments for ADetailer processing.
    model: DetectionModel enum is used for type-safe model selection.
    model_classes: For YOLO World models, specify classes as comma-separated string. 
    
    """
    
    # Detection settings
    model: DetectionModel = DetectionModel.FACE_YOLOV8N
    model_classes: str = ""  # For YOLO World models
    confidence: float = 0.3
    
    # Prompt settings (if empty, uses the original prompt from image.info)
    prompt: str = ""
    negative_prompt: str = ""
    
    # Mask filtering
    mask_min_ratio: float = 0.0
    mask_max_ratio: float = 1.0
    mask_k_largest: int = 0  # 0 = use all
    
    # Mask preprocessing
    x_offset: int = 0
    y_offset: int = 0
    dilate_erode: int = 4  # positive = dilate, negative = erode
    mask_merge_invert: str = "None"  # "None", "Merge", "Merge and Invert"
    
    # Inpainting settings
    denoising_strength: float = 0.4
    mask_blur: int = 4
    
    # Optionally override generation settings
    steps: Optional[int] = None  # None = use same as original
    cfg_scale: Optional[float] = None
    sampler: Optional[str] = None
    scheduler: Optional[str] = None
    seed: int = -1
    
    # Sorting
    sort_by: str = "none"  # "none", "left-to-right", "center-to-edge", "area"


@dataclass
class DetectionResult:
    """Result from detection phase."""
    
    predictions: PredictOutput
    masks: List[Image.Image]  # Preprocessed masks ready for inpainting
    preview: Optional[Image.Image]  # Detection visualization
    num_detections: int
    num_masks: int  # After filtering