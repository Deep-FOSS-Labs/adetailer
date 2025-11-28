#!/usr/bin/env python3
"""
ADetailer Detection CLI

Run detection on an image and save masks to disk.
This allows you to use the masks with other inpainting frameworks (e.g., ControlNet, Diffusers).

Usage:
    python main.py input.png
    python main.py input.png --model face_yolov8s.pt --confidence 0.4
    python main.py input.png --output ./my_output/ --model hand_yolov8n.pt

Output:
    <output_dir>/
        mask_0.png          # Binary mask for first detection
        mask_1.png          # Binary mask for second detection
        ...
        preview.png         # Original image with bounding boxes drawn
        detections.json     # Detection metadata (bboxes, confidences, etc.)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

from PIL import Image

from pipeline import ADetailer
from models import ADetailerConfig, DetectionModel, DetectionResult

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger: logging.Logger = logging.getLogger(__name__)


def get_model_by_name(model_name: str) -> DetectionModel:
    """
    Get DetectionModel enum by filename or enum name.
    
    Args:
        model_name: Either the filename (e.g., "face_yolov8n.pt") 
                   or enum name (e.g., "FACE_YOLOV8N")
    
    Returns:
        DetectionModel enum value
        
    Raises:
        ValueError: If model name is not found
    """
    # Try by value (filename)
    for model in DetectionModel:
        if model.value == model_name:
            return model
    
    # Try by name (enum name)
    model_name_upper: str = model_name.upper().replace(".", "_").replace("-", "_")
    for model in DetectionModel:
        if model.name == model_name_upper:
            return model
    
    # List available models
    available: List[str] = [f"  {m.name} ({m.value})" for m in DetectionModel]
    raise ValueError(
        f"Unknown model: {model_name}\n"
        f"Available models:\n" + "\n".join(available)
    )


def save_detection_results(
    result: DetectionResult,
    output_dir: Path,
    original_image: Image.Image,
) -> None:
    """
    Save detection results to disk.
    
    Args:
        result: DetectionResult from ADetailer.detect()
        output_dir: Directory to save outputs
        original_image: Original input image (for reference in metadata)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save masks
    for i, mask in enumerate(result.masks):
        mask_path: Path = output_dir / f"mask_{i}.png"
        mask.save(mask_path)
        logger.info("Saved mask: %s", mask_path)
    
    # Save preview (image with bounding boxes)
    if result.preview is not None:
        preview_path: Path = output_dir / "preview.png"
        result.preview.save(preview_path)
        logger.info("Saved preview: %s", preview_path)
    
    # Save metadata as JSON
    metadata: dict = {
        "num_detections": result.num_detections,
        "num_masks": result.num_masks,
        "image_size": {
            "width": original_image.width,
            "height": original_image.height,
        },
        "bboxes": [
            {
                "index": i,
                "bbox": list(bbox),  # [x1, y1, x2, y2]
                "mask_file": f"mask_{i}.png",
            }
            for i, bbox in enumerate(result.predictions.bboxes)
        ] if result.predictions.bboxes else [],
    }
    
    metadata_path: Path = output_dir / "detections.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata: %s", metadata_path)


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Run ADetailer detection on an image and save masks to disk.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py photo.png
  python main.py photo.png --model face_yolov8s.pt --confidence 0.4
  python main.py photo.png --model hand_yolov8n.pt --output ./hands/
  python main.py photo.png --model mediapipe_face_full

Available models:
  Face:   face_yolov8n.pt, face_yolov8s.pt, mediapipe_face_*
  Hand:   hand_yolov8n.pt
  Person: person_yolov8n-seg.pt, person_yolov8s-seg.pt
  World:  yolov8x-worldv2.pt (requires --model-classes)
        """,
    )
    
    # Required arguments
    parser.add_argument(
        "input",
        type=str,
        help="Path to input image",
    )
    
    # Optional arguments
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="./adetailer_output/",
        help="Output directory (default: ./adetailer_output/)",
    )
    parser.add_argument(
        "-m", "--model",
        type=str,
        default="face_yolov8n.pt",
        help="Detection model to use (default: face_yolov8n.pt)",
    )
    parser.add_argument(
        "--models-path",
        type=str,
        default="./models",
        help="Directory for detection models (default: ./models)",
    )
    parser.add_argument(
        "-c", "--confidence",
        type=float,
        default=0.3,
        help="Detection confidence threshold (default: 0.3)",
    )
    parser.add_argument(
        "--model-classes",
        type=str,
        default="",
        help="Classes for YOLO World model (comma-separated, e.g., 'face,hand')",
    )
    
    # Mask preprocessing options
    parser.add_argument(
        "--mask-min-ratio",
        type=float,
        default=0.0,
        help="Minimum mask area ratio (default: 0.0)",
    )
    parser.add_argument(
        "--mask-max-ratio",
        type=float,
        default=1.0,
        help="Maximum mask area ratio (default: 1.0)",
    )
    parser.add_argument(
        "--dilate-erode",
        type=int,
        default=4,
        help="Dilate (positive) or erode (negative) mask (default: 4)",
    )
    parser.add_argument(
        "--mask-k-largest",
        type=int,
        default=0,
        help="Keep only k largest masks, 0=all (default: 0)",
    )
    parser.add_argument(
        "--sort-by",
        type=str,
        choices=["none", "left-to-right", "center-to-edge", "area"],
        default="none",
        help="Sort order for detections (default: none)",
    )
    
    # Verbosity
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    args = parser.parse_args()
    
    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Validate input
    input_path: Path = Path(args.input)
    if not input_path.exists():
        logger.error("Input file not found: %s", input_path)
        return 1
    
    # Parse model
    try:
        model: DetectionModel = get_model_by_name(args.model)
    except ValueError as e:
        logger.error(str(e))
        return 1
    
    logger.info("Input: %s", input_path)
    logger.info("Model: %s", model.value)
    logger.info("Output: %s", args.output)
    
    # Load image
    try:
        image: Image.Image = Image.open(input_path).convert("RGB")
        logger.info("Image size: %dx%d", image.width, image.height)
    except Exception as e:
        logger.error("Failed to load image: %s", e)
        return 1
    
    # Initialize ADetailer
    try:
        ad: ADetailer = ADetailer(models_path=args.models_path)
    except Exception as e:
        logger.error("Failed to initialize ADetailer: %s", e)
        return 1
    
    # Build config
    config: ADetailerConfig = ADetailerConfig(
        model=model,
        model_classes=args.model_classes,
        confidence=args.confidence,
        mask_min_ratio=args.mask_min_ratio,
        mask_max_ratio=args.mask_max_ratio,
        mask_k_largest=args.mask_k_largest,
        dilate_erode=args.dilate_erode,
        sort_by=args.sort_by,
    )
    
    # Run detection
    logger.info("Running detection...")
    try:
        result: DetectionResult = ad.detect(image, config)
    except Exception as e:
        logger.error("Detection failed: %s", e)
        return 1
    
    logger.info("Detected %d object(s), %d mask(s) after filtering", 
                result.num_detections, result.num_masks)
    
    if result.num_masks == 0:
        logger.warning("No objects detected. Try lowering --confidence or using a different model.")
        # Still save empty results
        output_path: Path = Path(args.output)
        output_path.mkdir(parents=True, exist_ok=True)
        metadata: dict = {
            "num_detections": 0,
            "num_masks": 0,
            "image_size": {"width": image.width, "height": image.height},
            "bboxes": [],
        }
        with open(output_path / "detections.json", "w") as f:
            json.dump(metadata, f, indent=2)
        return 0
    
    # Save results
    output_path: Path = Path(args.output)
    save_detection_results(result, output_path, image)
    
    logger.info("Done! Results saved to: %s", output_path.absolute())
    return 0


if __name__ == "__main__":
    sys.exit(main())
