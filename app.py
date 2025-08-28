from flask import Flask, request, jsonify
import torch
from diffusers import FluxPipeline
import base64
from io import BytesIO
from PIL import Image
import os
import logging
from typing import List, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

class FluxLoraPipeline:
    def __init__(self, model_id: str = "black-forest-labs/FLUX.1-dev"):
        self.model_id = model_id
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lora_base_path = "/app/loras/"
        logger.info(f"Using device: {self.device}")

    def resolve_lora_path(self, lora_path: str) -> str:
        """
        Resolve LoRA path - if just a filename is provided, prepend the LoRA directory path

        Args:
            lora_path: Either a full path or just a filename

        Returns:
            Full path to the LoRA file
        """
        # If it's already a full path starting with /, use as-is
        if lora_path.startswith('/'):
            return lora_path

        # If it's just a filename, prepend the LoRA directory
        if not lora_path.endswith('.safetensors'):
            lora_path = f"{lora_path}.safetensors"

        return os.path.join(self.lora_base_path, lora_path)

    def load_model(self):
        """Load the Flux model"""
        if self.pipeline is None:
            logger.info("Loading Flux model...")
            self.pipeline = FluxPipeline.from_pretrained(
                self.model_id,
                torch_dtype=torch.bfloat16 if self.device == "cuda" else torch.float32
            )
            self.pipeline.to(self.device)
            logger.info("Flux model loaded successfully")

    def load_loras(self, lora_configs: List[dict]):
        """
        Load and apply multiple LoRAs to the pipeline

        Args:
            lora_configs: List of dicts with 'path' (filename or full path) and optional 'scale' keys
        """
        if self.pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        logger.info(f"Loading {len(lora_configs)} LoRAs...")

        for i, lora_config in enumerate(lora_configs):
            lora_input = lora_config.get('path')
            lora_scale = lora_config.get('scale', 1.0)

            # Resolve the path (handles both filenames and full paths)
            lora_path = self.resolve_lora_path(lora_input)

            if not os.path.exists(lora_path):
                logger.warning(f"LoRA not found: {lora_path} (input: {lora_input})")
                continue

            logger.info(f"Loading LoRA {i+1}: {lora_input} -> {lora_path} with scale {lora_scale}")
            self.pipeline.load_lora_weights(lora_path)
            self.pipeline.fuse_lora(lora_adapter_name=lora_path, lora_scale=lora_scale)

    def generate_image(self, prompt: str, **kwargs) -> Image.Image:
        """
        Generate an image using the Flux pipeline with loaded LoRAs

        Args:
            prompt: Text prompt for image generation
            **kwargs: Additional generation parameters

        Returns:
            PIL Image object
        """
        if self.pipeline is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Default generation parameters
        generation_params = {
            "prompt": prompt,
            "guidance_scale": kwargs.get("guidance_scale", 3.5),
            "num_inference_steps": kwargs.get("num_inference_steps", 20),
            "max_sequence_length": kwargs.get("max_sequence_length", 256),
            "height": kwargs.get("height", 1024),
            "width": kwargs.get("width", 1024),
        }

        logger.info(f"Generating image with prompt: {prompt[:50]}...")

        with torch.autocast(device_type=self.device, dtype=torch.bfloat16 if self.device == "cuda" else torch.float32):
            image = self.pipeline(**generation_params).images[0]

        return image

# Global pipeline instance
pipeline = FluxLoraPipeline()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "device": pipeline.device})

@app.route('/loras', methods=['GET'])
def list_loras():
    """List available LoRA files"""
    try:
        lora_dir = "/app/loras/"
        if os.path.exists(lora_dir):
            lora_files = [f for f in os.listdir(lora_dir) if f.endswith('.safetensors')]
            lora_files.sort()  # Sort alphabetically
            return jsonify({
                "available_loras": lora_files,
                "count": len(lora_files),
                "base_path": lora_dir
            })
        else:
            return jsonify({
                "available_loras": [],
                "count": 0,
                "error": "LoRA directory not found"
            }), 404
    except Exception as e:
        logger.error(f"Error listing LoRAs: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/generate', methods=['POST'])
def generate_image():
    """Generate image endpoint"""
    try:
        data = request.get_json()

        if not data or 'prompt' not in data:
            return jsonify({"error": "Prompt is required"}), 400

        prompt = data['prompt']
        lora_configs = data.get('loras', [])
        generation_params = data.get('params', {})

        # Load model if not already loaded
        if pipeline.pipeline is None:
            pipeline.load_model()

        # Load LoRAs if provided
        if lora_configs:
            pipeline.load_loras(lora_configs)

        # Generate image
        image = pipeline.generate_image(prompt, **generation_params)

        # Convert to base64
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return jsonify({
            "success": True,
            "image": img_str,
            "format": "base64",
            "mime_type": "image/png"
        })

    except Exception as e:
        logger.error(f"Error generating image: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/unload_loras', methods=['POST'])
def unload_loras():
    """Unload all LoRAs from the pipeline"""
    try:
        if pipeline.pipeline is None:
            return jsonify({"error": "Model not loaded"}), 400

        pipeline.pipeline.unfuse_lora()
        return jsonify({"success": True, "message": "LoRAs unloaded"})

    except Exception as e:
        logger.error(f"Error unloading LoRAs: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=False)
