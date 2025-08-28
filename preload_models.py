#!/usr/bin/env python3
"""
Preload models script for Runpod deployment
This script can be run during container startup to preload the Flux model
"""

import os
import torch
from diffusers import FluxPipeline
import logging
from huggingface_hub import login

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def preload_flux_model():
    """Preload the Flux model to reduce cold start time"""
    try:
        logger.info("Starting Flux model preload...")

        # Login to Hugging Face if token is provided
        hf_token = os.getenv('HF_TOKEN')
        if hf_token:
            login(hf_token)
            logger.info("Logged in to Hugging Face")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")

        # Load model with appropriate dtype
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        logger.info("Loading Flux.1-dev model...")
        pipeline = FluxPipeline.from_pretrained(
            "blackforestlabs/FLUX.1-dev",
            torch_dtype=dtype,
            cache_dir="/app/models"
        )

        # Move to device
        pipeline.to(device)

        # Warm up the model with a small generation
        logger.info("Warming up model...")
        with torch.no_grad():
            with torch.autocast(device_type=device, dtype=dtype):
                _ = pipeline(
                    prompt="warmup",
                    num_inference_steps=1,
                    guidance_scale=0.0,
                    height=256,
                    width=256
                )

        logger.info("✅ Flux model preloaded successfully!")

        # Clean up
        del pipeline
        torch.cuda.empty_cache() if device == "cuda" else None

    except Exception as e:
        logger.error(f"❌ Failed to preload model: {e}")
        raise

def main():
    """Main preload function"""
    logger.info("🚀 Starting model preload process...")

    try:
        preload_flux_model()
        logger.info("🎉 Model preload completed successfully!")
    except Exception as e:
        logger.error(f"💥 Model preload failed: {e}")
        exit(1)

if __name__ == "__main__":
    main()
