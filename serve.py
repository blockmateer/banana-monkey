import gc
import argparse
import asyncio
import os
from io import BytesIO
from time import time
from PIL import Image
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

# ============================================================================
# EARLY OPTIMIZATIONS - must be set BEFORE importing torch/cuda libraries
# ============================================================================

# PyTorch CUDA memory allocator optimization - reduces fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Auto-detect CPU cores for xatlas BEFORE importing o_voxel/cumesh
# This must be done early, before xatlas TaskScheduler is initialized
def _detect_cpu_limit():
    """Detect available CPU cores from cgroup or fallback to nproc."""
    if os.environ.get("XATLAS_NUM_THREADS"):
        return  # Already set explicitly

    cpu_count = None

    # Try cgroup v2
    try:
        with open("/sys/fs/cgroup/cpu.max", "r") as f:
            parts = f.read().strip().split()
            if parts[0] != "max" and len(parts) >= 2:
                quota, period = int(parts[0]), int(parts[1])
                if period > 0:
                    cpu_count = quota // period
    except (FileNotFoundError, ValueError, IndexError):
        pass

    # Try cgroup v1
    if not cpu_count:
        try:
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r") as f:
                quota = int(f.read().strip())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r") as f:
                period = int(f.read().strip())
            if quota > 0 and period > 0:
                cpu_count = quota // period
        except (FileNotFoundError, ValueError):
            pass

    # Fallback to os.cpu_count()
    if not cpu_count or cpu_count <= 0:
        cpu_count = os.cpu_count() or 1

    # Cap threads for xatlas stability
    # More threads cause contention on complex chart sections
    max_xatlas_threads = 13
    if cpu_count > max_xatlas_threads:
        print(f"XATLAS_NUM_THREADS: capping from {cpu_count} to {max_xatlas_threads} for stability")
        cpu_count = max_xatlas_threads

    os.environ["XATLAS_NUM_THREADS"] = str(cpu_count)
    print(f"XATLAS_NUM_THREADS set to: {cpu_count}")

_detect_cpu_limit()

import torch
# Disable cudnn benchmark for predictable memory usage
torch.backends.cudnn.benchmark = False

import uvicorn
from loguru import logger
from fastapi import FastAPI, UploadFile, File, APIRouter, Form, Query
from typing import List
from fastapi.responses import Response, StreamingResponse
from starlette.datastructures import State

import o_voxel
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from multiview_generator import MultiviewGenerator


def get_args() -> argparse.Namespace:
    """ Function for getting arguments """
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10006)
    return parser.parse_args()


def clean_vram() -> None:
    """ Function for cleaning VRAM with full synchronization. """
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


executor = ThreadPoolExecutor(max_workers=1)

class MyFastAPI(FastAPI):
    state: State
    router: APIRouter
    version: str


@asynccontextmanager
async def lifespan(app: MyFastAPI) -> AsyncIterator[None]:
    logger.info("Loading Trellis 2 generator models ...")
    try:
        app.state.trellis_generator = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
        app.state.trellis_generator.to("cuda")
        logger.info("Trellis 2 loaded successfully")
    except Exception as e:
        logger.exception(f"Exception during Trellis 2 loading: {e}")
        raise SystemExit("Trellis 2 failed to load → exiting server")

    clean_vram()

    logger.info("Loading Qwen multiview generator ...")
    try:
        app.state.multiview_generator = MultiviewGenerator(
            device="cuda",
        )
        app.state.multiview_generator.load()
        logger.info("Qwen multiview generator loaded successfully")
    except Exception as e:
        logger.exception(f"Exception during Qwen loading: {e}")
        raise SystemExit("Qwen multiview generator failed to load → exiting server")

    clean_vram()

    # Warmup: run full generation to pre-compile ALL CUDA kernels
    logger.info("Warming up pipeline with full generation...")
    try:
        # Use sample image for realistic warmup (or gray fallback)
        warmup_image_path = os.path.join(os.path.dirname(__file__), "sample_image.png")
        if os.path.exists(warmup_image_path):
            warmup_image = Image.open(warmup_image_path)
            logger.info(f"  Using sample image: {warmup_image_path}")
        else:
            warmup_image = Image.new("RGB", (512, 512), color=(128, 128, 128))
            logger.info("  Using synthetic gray image")

        # Run FULL generation block to warmup all CUDA kernels
        _ = generation_block(warmup_image, seed=42)
        logger.success("Warmup complete!")
    except Exception as e:
        logger.warning(f"Warmup failed (non-critical): {e}")

    clean_vram()

    yield


def warmup_generation(image: Image.Image, app: MyFastAPI):
    """Run a warmup generation to pre-compile CUDA kernels."""
    # Step 1: Warmup Qwen multiview
    logger.info("  Warming up Qwen multiview generator...")
    multiview_images = app.state.multiview_generator.generate(
        image=image,
        seed=42,
    )
    clean_vram()

    # Step 2: Warmup Trellis
    logger.info("  Warming up Trellis...")
    mesh = app.state.trellis_generator.run_multi_image(
        images=multiview_images,
        seed=42,
        pipeline_type="1024_cascade",
        mode="multidiffusion",
        sparse_structure_sampler_params={"steps": 12, "guidance_strength": 7.5},
        shape_slat_sampler_params={"steps": 12, "guidance_strength": 3.0},
        tex_slat_sampler_params={"steps": 12, "guidance_strength": 3.0},
    )[0]
    clean_vram()


app = MyFastAPI(title="404 Base Miner Service", version="0.0.0")
app.router.lifespan_context = lifespan


def generation_block(
    prompt_image: Image.Image,
    seed: int = 42,
):
    """
    Function for 3D data generation using provided image.

    Pipeline:
    1. Generate multi-view images from input using Qwen ImageEdit + LoRA
    2. Pass multi-view images to TRELLIS for 3D generation
    """

    # Clean before generation to prevent accumulation
    clean_vram()

    t_start = time()
    try:
        # Step 1: Generate multi-view images using Qwen
        logger.info("Generating multi-view images with Qwen...")
        t_multiview_start = time()
        multiview_images = app.state.multiview_generator.generate(
            image=prompt_image,
            seed=seed,
        )
        logger.debug(f"Qwen generation took: {(time() - t_multiview_start):.2f} secs")
        logger.info(f"Generated {len(multiview_images)} views")

        # Save multiview images for debugging
        for i, img in enumerate(multiview_images):
            img.save(f"/tmp/multiview_{i}.png")

        clean_vram()

        # Step 2: Generate 3D mesh using TRELLIS with multi-view images
        # Uses inject_sampler approach (averages predictions at each step)
        logger.info(f"Generating 3D mesh with TRELLIS (seed={seed})...")
        t_trellis_start = time()
        mesh = app.state.trellis_generator.run_multi_image(
            images=multiview_images,
            seed=seed,
            pipeline_type="1024_cascade",
            mode="multidiffusion",
            # Explicit guidance parameters for better quality/consistency
            sparse_structure_sampler_params={
                "steps": 12,
                "guidance_strength": 7.5,  # Higher = closer to conditioning
            },
            shape_slat_sampler_params={
                "steps": 12,
                "guidance_strength": 3.0,  # Lower = more creative
            },
            tex_slat_sampler_params={
                "steps": 12,
                "guidance_strength": 3.0,
            },
        )[0]
        logger.debug(f"TRELLIS generation took: {(time() - t_trellis_start):.2f} secs")

        mesh.simplify()

        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=1000000,
            texture_size=1024,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            remove_inner_faces=False,
            verbose=True
        )

        buffer = BytesIO()
        glb.export(buffer, extension_webp=False, file_type="glb")
        buffer.seek(0)

        t_get_model = time()
        logger.debug(f"Model Generation took: {(t_get_model - t_start)} secs.")

        return buffer
    finally:
        # Always clean VRAM, even on error
        clean_vram()
        t_gc = time()
        logger.debug(f"Garbage Collection took: {(t_gc - t_start)} secs")


@app.post("/generate")
async def generate_model(
    prompt_image_file: UploadFile = File(...),
    seed: int = Form(42),
) -> Response:
    """
    Generates a 3D model as GLB file from a single image.

    Pipeline:
    1. Generate multi-view images from input using Qwen ImageEdit + LoRA
    2. Pass multi-view images to TRELLIS for 3D generation

    Args:
        prompt_image_file: Input image file
        seed: Random seed for generation
    """

    logger.info("Task received.")

    contents = await prompt_image_file.read()
    image = Image.open(BytesIO(contents))

    loop = asyncio.get_running_loop()
    buffer = await loop.run_in_executor(
        executor, generation_block, image, seed
    )
    buffer_size = len(buffer.getvalue())
    buffer.seek(0)
    logger.info(f"Task completed.")

    async def generate_chunks():
        chunk_size = 1024 * 1024  # 1 MB
        while chunk := buffer.read(chunk_size):
            yield chunk

    return StreamingResponse(
        generate_chunks(),
        media_type="application/octet-stream",
        headers={"Content-Length": str(buffer_size)}
    )


@app.get("/version", response_model=str)
async def version() -> str:
    """ Returns current endpoint version."""
    return app.version


@app.get("/health")
def health_check() -> dict[str, str]:
    """ Return if the server is alive """
    return {"status": "healthy"}


if __name__ == "__main__":
    args: argparse.Namespace  = get_args()
    uvicorn.run(app, host=args.host, port=args.port, reload=False)
