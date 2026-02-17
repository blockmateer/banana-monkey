"""
Multi-view image generator using Qwen-2511 ImageEdit with LoRA.
Generates 3 consistent views from a single input image.
"""
import math
import time
from typing import List, Optional

import torch
from PIL import Image
from diffusers import QwenImageEditPlusPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.models import QwenImageTransformer2DModel
from loguru import logger


# 2-view prompts for Qwen with Multiple-Angles LoRA + original image
# The 3rd view is the original image (most accurate representation)
MULTIVIEW_PROMPTS = [
    # 1. Front-left quarter (315°) - eye-level
    "<sks> front-left quarter view eye-level shot medium shot. Turn background neutral solid color contrasting with object. Keep object fully visible. Sharpen details.",
    # 2. Front-right quarter (45°) - eye-level
    "<sks> front-right quarter view eye-level shot medium shot. Turn background neutral solid color contrasting with object. Keep object fully visible. Sharpen details.",
    # 3. Original image - added directly without Qwen editing
]

VIEW_NAMES = ["front-left", "front-right", "original"]


class MultiviewGenerator:
    """
    Generates multi-view images from a single input image using Qwen ImageEdit + LoRA.

    Output views (3 views):
    - View 0: front-left quarter (315°)
    - View 1: front-right quarter (45°)
    - View 2: back (180°)
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen-Image-Edit-2511",
        lora_lightning_path: str = "lightx2v/Qwen-Image-Edit-2511-Lightning",
        lora_lightning_filename: str = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
        lora_angles_path: str = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA",
        lora_angles_filename: str = "qwen-image-edit-2511-multiple-angles-lora.safetensors",
        device: str = "cuda",
        dtype: str = "bf16",
        num_inference_steps: int = 4,
        true_cfg_scale: float = 1.0,
        height: int = 1024,
        width: int = 1024,
    ):
        self.model_path = model_path
        self.lora_lightning_path = lora_lightning_path
        self.lora_lightning_filename = lora_lightning_filename
        self.lora_angles_path = lora_angles_path
        self.lora_angles_filename = lora_angles_filename
        self.device = device
        self.dtype = self._resolve_dtype(dtype)
        self.num_inference_steps = num_inference_steps
        self.true_cfg_scale = true_cfg_scale
        self.height = height
        self.width = width

        self.pipeline = None
        self.rembg_model = None

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        mapping = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        resolved = mapping.get(dtype.lower(), torch.bfloat16)
        if not torch.cuda.is_available() and resolved in {torch.float16, torch.bfloat16}:
            return torch.float32
        return resolved

    def _get_scheduler_config(self) -> dict:
        """Return scheduler configuration for image editing."""
        return {
            "base_image_seq_len": 256,
            "base_shift": math.log(3),
            "invert_sigmas": False,
            "max_image_seq_len": 8192,
            "max_shift": math.log(3),
            "num_train_timesteps": 1000,
            "shift": 1.0,
            "shift_terminal": None,
            "stochastic_sampling": False,
            "time_shift_type": "exponential",
            "use_beta_sigmas": False,
            "use_dynamic_shifting": True,
            "use_exponential_sigmas": False,
            "use_karras_sigmas": False,
        }

    def load(self):
        """Load the Qwen pipeline with LoRAs."""
        logger.info("Loading Qwen ImageEdit pipeline...")
        t1 = time.time()

        # Load transformer
        transformer = QwenImageTransformer2DModel.from_pretrained(
            self.model_path,
            subfolder="transformer",
            torch_dtype=self.dtype
        )

        # Create scheduler
        scheduler = FlowMatchEulerDiscreteScheduler.from_config(self._get_scheduler_config())

        # Create pipeline
        self.pipeline = QwenImageEditPlusPipeline.from_pretrained(
            self.model_path,
            transformer=transformer,
            scheduler=scheduler,
            torch_dtype=self.dtype
        )

        # Load Lightning LoRA (speed optimization - 4 steps)
        logger.info(f"Loading Lightning LoRA from {self.lora_lightning_path}...")
        self.pipeline.load_lora_weights(
            self.lora_lightning_path,
            weight_name=self.lora_lightning_filename,
            adapter_name="lightning"
        )

        # Load Multiple-angles LoRA (camera rotation - 96 poses)
        logger.info(f"Loading Multiple-angles LoRA from {self.lora_angles_path}...")
        self.pipeline.load_lora_weights(
            self.lora_angles_path,
            weight_name=self.lora_angles_filename,
            adapter_name="angles"
        )

        # Activate both LoRAs together
        self.pipeline.set_adapters(["lightning", "angles"], adapter_weights=[1.0, 1.0])
        logger.info("Both LoRAs activated: lightning + angles")

        # Move to device
        self.pipeline = self.pipeline.to(self.device)

        # Load BiRefNet for background removal
        from trellis2.pipelines.rembg import BiRefNet
        self.rembg_model = BiRefNet("ZhengPeng7/BiRefNet")
        self.rembg_model.to(self.device)

        load_time = time.time() - t1
        logger.success(f"Qwen pipeline ready ({load_time:.2f}s). Device: {self.device}, dtype: {self.dtype}")

    def to(self, device: str):
        """Move pipeline to device."""
        self.device = device
        if self.pipeline is not None:
            self.pipeline.to(device)
        if self.rembg_model is not None:
            self.rembg_model.to(device)

    def _prepare_input_image(self, image: Image.Image, megapixels: float = 1.0) -> Image.Image:
        """Prepare input image with proper size."""
        if image.mode != 'RGB':
            image = image.convert('RGB')

        total = int(megapixels * 1024 * 1024)
        scale_by = math.sqrt(total / (image.width * image.height))
        width = round(image.width * scale_by)
        height = round(image.height * scale_by)

        return image.resize((width, height), Image.Resampling.LANCZOS)

    def remove_background(self, image: Image.Image) -> Image.Image:
        """Remove background from image using BiRefNet."""
        if image.mode != 'RGB':
            image = image.convert('RGB')
        return self.rembg_model(image)

    def _edit_image(
        self,
        image: Image.Image,
        seed: int,
        prompt: str,
        negative_prompt: Optional[str] = None
    ) -> Image.Image:
        """
        Edit single image using Qwen.

        Args:
            image: Input image to edit
            seed: Random seed
            prompt: Prompt for editing
            negative_prompt: Negative prompt

        Returns:
            Edited image
        """
        if self.pipeline is None:
            raise RuntimeError("Qwen pipeline not loaded. Call load() first.")

        # Prepare image
        image = self._prepare_input_image(image)

        if negative_prompt is None:
            negative_prompt = "NSFW, (worst quality:2), (low quality:2)"

        # Generate
        generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipeline(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            generator=generator,
            num_inference_steps=self.num_inference_steps,
            true_cfg_scale=self.true_cfg_scale,
            height=self.height,
            width=self.width,
        )

        return result.images[0]

    @torch.no_grad()
    def generate(
        self,
        image: Image.Image,
        num_inference_steps: Optional[int] = None,
        seed: int = -1,
    ) -> List[Image.Image]:
        """
        Generate 3 multi-view images from a single input image.

        Args:
            image: Input PIL Image
            num_inference_steps: Number of diffusion steps (ignored, uses Lightning LoRA default of 4)
            seed: Random seed (-1 for random)

        Returns:
            List of 3 PIL Images: front-left, front-right, and original (with background removed)
        """
        if self.pipeline is None:
            raise RuntimeError("Pipeline not loaded. Call load() first.")

        if seed < 0:
            seed = torch.randint(0, 2**31 - 1, (1,)).item()

        logger.info(f"Generating multi-view images with Qwen (seed={seed})...")
        views = []

        # Generate 2 rotated views with Qwen
        for i, prompt in enumerate(MULTIVIEW_PROMPTS[:2]):  # Only first 2 prompts
            logger.info(f"  View {i+1}/3: {VIEW_NAMES[i]}")
            view = self._edit_image(
                image=image,
                seed=seed,
                prompt=prompt,
            )
            views.append(view)

        # 3rd view is the original image (most accurate)
        logger.info(f"  View 3/3: {VIEW_NAMES[2]} (original)")
        views.append(image)

        logger.info("Removing backgrounds...")
        views_with_alpha = [self.remove_background(view) for view in views]

        logger.success(f"Generated {len(views_with_alpha)} views with alpha")
        return views_with_alpha
