"""
ADetailer Standalone Pipeline - Post-processing workflow

This module provides ADetailer functionality for use with stable-diffusion-cpp-python.

Workflow:
    1. Generate an image with stable_diffusion_cpp
    2. Pass it to ADetailer for detection and masking
    3. ADetailer sends masks + image back to stable_diffusion_cpp for inpainting
    4. Returns List[Image.Image] (same type as sd.generate_image)

Usage:
    from stable_diffusion_cpp import StableDiffusion
    from adetailer_pipeline import ADetailer, ADetailerArgs, DetectionModel
    
    sd = StableDiffusion(model_path="model.safetensors")
    ad = ADetailer(models_path="./models")
    
    # Generate
    images = sd.generate_image(prompt="a woman in a garden")
    
    # Enhance faces - returns List[Image.Image] like sd.generate_image
    enhanced = ad.process(images[0], sd)
    enhanced[0].save("output.png")
    
    # Chain more pipelines...
    even_better = another_pipeline.process(enhanced[0], sd)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
from PIL import Image, ImageFilter

# Import from the adetailer package (detection functions)
from adetailer.core import (
    PredictOutput,
    mediapipe_predict,
    ultralytics_predict,
)
from adetailer.core.mask import (
    dilate_erode,
    is_all_black,
    offset,
    sort_bboxes,
)

# Import our model management
from models import DetectionModel, ModelManager

try:
    from stable_diffusion_cpp import StableDiffusion
except ImportError:
    raise ImportError(
        "stable_diffusion_cpp is required for ADetailer pipeline. "
        "Please install stable-diffusion-cpp-python separately as it needs to be compiled according to GPU architecture."
    )

logger: logging.Logger = logging.getLogger(__name__)
from models import ADetailerConfig, DetectionResult

class ADetailer:
    """
    ADetailer post-processor for stable-diffusion-cpp-python.
    
    Returns List[Image.Image] to match sd.generate_image() output,
    allowing easy pipeline chaining.
    
    Example:
        sd = StableDiffusion(model_path="...")
        ad = ADetailer(models_path="./models")
        
        images = sd.generate_image(prompt="...")
        enhanced = ad.process(images[0], sd)  # Returns List[Image.Image]
        enhanced[0].save("output.png")
    """
    
    def __init__(self, models_path: Optional[str | Path] = None) -> None:
        """
        Initialize ADetailer.
        
        Args:
            models_path: Directory for detection models. 
                        Defaults to "./models".
                        Models are downloaded automatically if not present.
        """
        self._model_manager: ModelManager = ModelManager(models_path)
        logger.info(
            "ADetailer initialized with models directory: %s",
            self._model_manager.models_path.absolute()
        )

    
    def detect(
        self,
        image: Image.Image,
        config: ADetailerConfig,
    ) -> DetectionResult:
        """
        Run detection and generate masks.
        
        This is the first phase - detect objects and create masks.
        You can inspect the results before proceeding to inpainting.
        
        Args:
            image: PIL Image to process
            args: Detection/mask settings
            
        Returns:
            DetectionResult with predictions and preprocessed masks
        """
        model: DetectionModel = config.model
        
        logger.debug("Running detection with model: %s", model.value)

        model_path: str = self._model_manager.model_path(model)
        # Run detection
        pred: PredictOutput
        if model.is_mediapipe():
            pred = mediapipe_predict(
                model_path,  # For mediapipe, this is just the model name
                image,
                confidence=config.confidence,
            )
        else:
            pred = ultralytics_predict(
                model_path,
                image,
                confidence=config.confidence,
                classes=config.model_classes,
            )
        
        num_detections: int = len(pred.masks) if pred.masks else 0
        
        if num_detections == 0:
            logger.debug("No objects detected")
            return DetectionResult(
                predictions=pred,
                masks=[],
                preview=pred.preview,
                num_detections=0,
                num_masks=0,
            )
        
        logger.debug("Detected %d object(s)", num_detections)
        
        # Preprocess masks
        masks: List[Image.Image] = self._preprocess_masks(pred, image, config)
        logger.debug("%d mask(s) after filtering/preprocessing", len(masks))
        
        return DetectionResult(
            predictions=pred,
            masks=masks,
            preview=pred.preview,
            num_detections=num_detections,
            num_masks=len(masks),
        )
    
    def inpaint(
        self,
        image: Image.Image,
        mask: Image.Image,
        sd: "StableDiffusion",
        config: ADetailerConfig,
        prompt: str = "",
        negative_prompt: str = "",
    ) -> Image.Image:
        """
        Inpaint a single masked region.
        
        Args:
            image: Input image
            mask: Mask (white = area to inpaint)
            sd: StableDiffusion instance for inpainting
            args: Inpainting settings
            prompt: Prompt for inpainting
            negative_prompt: Negative prompt
            
        Returns:
            Inpainted PIL Image
        """
        # stable-diffusion-cpp expects: 0 = masked (inpaint), 255 = keep
        # Our masks are: 255 = inpaint, 0 = keep
        # So we invert
        mask_array: np.ndarray = np.array(mask)
        mask_for_sd: Image.Image = Image.fromarray(255 - mask_array)
        
        # Apply blur
        if config.mask_blur > 0:
            mask_for_sd = mask_for_sd.filter(
                ImageFilter.GaussianBlur(radius=config.mask_blur)
            )
        
        # Determine prompts - use provided, then args, then from image.info
        final_prompt: str = prompt or config.prompt or image.info.get("prompt", "")
        final_negative: str = negative_prompt or config.negative_prompt or image.info.get("negative_prompt", "")
        
        # Build generation kwargs
        gen_kwargs: dict = {
            "prompt": final_prompt,
            "negative_prompt": final_negative,
            "init_image": image,
            "mask_image": mask_for_sd,
            "width": image.width,
            "height": image.height,
            "strength": config.denoising_strength,
            "batch_count": 1,
        }
        
        # Optional overrides
        if config.steps is not None:
            gen_kwargs["sample_steps"] = config.steps
        if config.cfg_scale is not None:
            gen_kwargs["cfg_scale"] = config.cfg_scale
        if config.sampler is not None:
            gen_kwargs["sample_method"] = config.sampler
        if config.scheduler is not None:
            gen_kwargs["scheduler"] = config.scheduler
        if config.seed >= 0:
            gen_kwargs["seed"] = config.seed
        
        logger.debug("Inpainting with strength=%.2f", config.denoising_strength)
        
        # Run inpainting
        outputs: List[Image.Image] = sd.generate_image(**gen_kwargs)
        
        if outputs:
            return outputs[0]
        return image
    
    def process(
        self,
        image: Union[Image.Image, str, Path],
        sd: "StableDiffusion",
        configs: List[ADetailerConfig],
        prompt: str = "",
        negative_prompt: str = "",
    ) -> List[Image.Image]:
        """
        Run the full ADetailer pipeline with multiple passes: detect → mask → inpaint.
        
        Each config represents a pass (e.g., face detection, then hand detection).
        Returns List[Image.Image] to match sd.generate_image() output format,
        enabling easy pipeline chaining.
        
        Args:
            image: Input image (PIL Image or path)
            sd: StableDiffusion instance for inpainting
            configs: List of ADetailerConfig for each pass. Each pass uses a different
                    model/settings. Example: [face_config, hand_config, body_config]
            prompt: Global prompt for inpainting (overrides config.prompt if set)
            negative_prompt: Global negative prompt (overrides config.negative_prompt if set)
            
        Returns:
            List[Image.Image] containing the enhanced image (single item list)
            The image.info dict is preserved and updated with ADetailer metadata.
            
        Example:
            # Single pass (face only)
            enhanced = ad.process(image, sd, [ADetailerConfig(model=DetectionModel.FACE_YOLOV8N)])
            
            # Multi-pass (face then hands)
            enhanced = ad.process(image, sd, [
                ADetailerConfig(model=DetectionModel.FACE_YOLOV8N, denoising_strength=0.4),
                ADetailerConfig(model=DetectionModel.HAND_YOLOV8N, denoising_strength=0.3),
            ])
        """
        # Load image if path
        current_image: Image.Image
        if isinstance(image, (str, Path)):
            current_image = Image.open(image).convert("RGB")
        else:
            current_image = image.convert("RGB")
        
        # Preserve original info dict
        original_info: dict = dict(current_image.info) if hasattr(current_image, 'info') else {}
        
        # Track metadata for all passes
        passes_metadata: List[dict] = []
        total_detections: int = 0
        total_inpainted: int = 0
        
        # Run each pass
        for pass_idx, config in enumerate(configs):
            logger.info(
                "Pass %d/%d: Running detection with %s (confidence=%.2f)",
                pass_idx + 1, len(configs), config.model.value, config.confidence
            )
            
            # Phase 1: Detection
            detection: DetectionResult = self.detect(current_image, config)
            
            if not detection.masks:
                logger.info("Pass %d: No objects detected, skipping", pass_idx + 1)
                passes_metadata.append({
                    "model": config.model.value,
                    "num_detections": 0,
                    "num_inpainted": 0,
                })
                continue
            
            # Phase 2: Inpaint each mask for this pass
            num_inpainted: int = 0
            
            for i, mask in enumerate(detection.masks):
                logger.info(
                    "Pass %d: Inpainting region %d/%d (strength=%.2f)",
                    pass_idx + 1, i + 1, len(detection.masks), config.denoising_strength
                )
                current_image = self.inpaint(
                    current_image,
                    mask,
                    sd,
                    config,
                    prompt,
                    negative_prompt,
                )
                num_inpainted += 1
            
            total_detections += detection.num_detections
            total_inpainted += num_inpainted
            
            passes_metadata.append({
                "model": config.model.value,
                "confidence": config.confidence,
                "denoising_strength": config.denoising_strength,
                "num_detections": detection.num_detections,
                "num_inpainted": num_inpainted,
            })
            
            logger.info(
                "Pass %d complete: %d detected, %d inpainted",
                pass_idx + 1, detection.num_detections, num_inpainted
            )
        
        logger.info(
            "ADetailer complete: %d passes, %d total detected, %d total inpainted",
            len(configs), total_detections, total_inpainted
        )
        
        # Update info dict with ADetailer metadata
        current_image.info = original_info
        current_image.info["adetailer"] = {
            "num_passes": len(configs),
            "total_detections": total_detections,
            "total_inpainted": total_inpainted,
            "passes": passes_metadata,
        }
        
        return [current_image]
    
    def _preprocess_masks(
        self,
        pred: PredictOutput,
        image: Image.Image,
        args: ADetailerConfig,
    ) -> List[Image.Image]:
        """Preprocess masks: filter, offset, dilate/erode, merge."""
        
        if not pred.masks:
            return []
        
        masks: List[Image.Image] = list(pred.masks)
        bboxes: List[list] = list(pred.bboxes)
        
        # Filter by size ratio
        if args.mask_min_ratio > 0 or args.mask_max_ratio < 1:
            w, h = image.size
            area: int = w * h
            
            filtered_masks: List[Image.Image] = []
            filtered_bboxes: List[list] = []
            for mask, bbox in zip(masks, bboxes):
                mask_area: float = np.array(mask).sum() / 255
                ratio: float = mask_area / area
                if args.mask_min_ratio <= ratio <= args.mask_max_ratio:
                    filtered_masks.append(mask)
                    filtered_bboxes.append(bbox)
            
            masks = filtered_masks
            bboxes = filtered_bboxes
        
        if not masks:
            return []
        
        # Sort
        if args.sort_by != "none" and bboxes:
            w, h = image.size
            sort_map: dict[str, int] = {
                "left-to-right": 1,
                "center-to-edge": 2,
                "area": 3,
            }
            sort_by: int = sort_map.get(args.sort_by, 0)
            if sort_by > 0:
                indices: list = sort_bboxes(bboxes, sort_by, w, h)
                masks = [masks[i] for i in indices]
                bboxes = [bboxes[i] for i in indices]
        
        # Keep top k
        if args.mask_k_largest > 0:
            areas: List[float] = [np.array(m).sum() for m in masks]
            indices: np.ndarray = np.argsort(areas)[::-1][:args.mask_k_largest]
            masks = [masks[i] for i in indices]
        
        # Process each mask
        processed: List[Image.Image] = []
        for mask in masks:
            processed_mask: Image.Image = mask
            
            # Offset
            if args.x_offset != 0 or args.y_offset != 0:
                processed_mask = offset(processed_mask, args.x_offset, args.y_offset)
            
            # Dilate/Erode
            if args.dilate_erode != 0:
                processed_mask = dilate_erode(processed_mask, args.dilate_erode)
            
            if not is_all_black(processed_mask):
                processed.append(processed_mask)
        
        if not processed:
            return []
        
        # Merge if requested
        if args.mask_merge_invert == "Merge":
            merged: Image.Image = processed[0].copy()
            for m in processed[1:]:
                merged = Image.fromarray(np.maximum(np.array(merged), np.array(m)))
            return [merged]
        
        elif args.mask_merge_invert == "Merge and Invert":
            merged: Image.Image = processed[0].copy()
            for m in processed[1:]:
                merged = Image.fromarray(np.maximum(np.array(merged), np.array(m)))
            return [Image.fromarray(255 - np.array(merged))]
        
        return processed

