#!/usr/bin/env python3
"""
Test script for the Flux.D LoRA Chain endpoint
Run this locally to test the API before deploying to Runpod
"""

import requests
import json
import base64
from PIL import Image
import io
import time
import argparse

def test_health_check(base_url: str = "http://localhost:8000"):
    """Test the health check endpoint"""
    print("🩺 Testing health check...")
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code == 200:
            print("✅ Health check passed!")
            print(f"   Status: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Health check error: {e}")

def test_basic_generation(base_url: str = "http://localhost:8000", save_image: bool = False):
    """Test basic image generation without LoRAs"""
    print("\n🎨 Testing basic image generation...")

    payload = {
        "prompt": "A beautiful sunset over mountains, photorealistic style",
        "params": {
            "guidance_scale": 3.5,
            "num_inference_steps": 15,  # Faster for testing
            "height": 512,
            "width": 512
        }
    }

    try:
        start_time = time.time()
        response = requests.post(
            f"{base_url}/generate",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        end_time = time.time()

        if response.status_code == 200:
            result = response.json()
            print(f"✅ Basic generation successful! ({end_time - start_time:.2f}s)")
            if save_image and 'image' in result:
                # Decode and save the image
                image_data = base64.b64decode(result['image'])
                image = Image.open(io.BytesIO(image_data))
                image.save("test_output_basic.png")
                print("   💾 Image saved as test_output_basic.png")
        else:
            print(f"❌ Generation failed: {response.status_code}")
            print(f"   Error: {response.text}")

    except Exception as e:
        print(f"❌ Generation error: {e}")

def test_lora_generation(base_url: str = "http://localhost:8000", save_image: bool = False):
    """Test image generation with mock LoRA configuration"""
    print("\n🎭 Testing LoRA generation (mock paths)...")

    payload = {
        "prompt": "A portrait in artistic style",
        "loras": [
            {
                "path": "/mock/path/to/artistic_style.safetensors",
                "scale": 0.8
            },
            {
                "path": "/mock/path/to/portrait_enhancement.safetensors",
                "scale": 0.6
            }
        ],
        "params": {
            "guidance_scale": 4.0,
            "num_inference_steps": 15,
            "height": 512,
            "width": 512
        }
    }

    try:
        start_time = time.time()
        response = requests.post(
            f"{base_url}/generate",
            json=payload,
            headers={"Content-Type": "application/json"}
        )
        end_time = time.time()

        if response.status_code == 200:
            result = response.json()
            print(f"✅ LoRA generation successful! ({end_time - start_time:.2f}s)")
            if save_image and 'image' in result:
                image_data = base64.b64decode(result['image'])
                image = Image.open(io.BytesIO(image_data))
                image.save("test_output_lora.png")
                print("   💾 Image saved as test_output_lora.png")
        else:
            print(f"❌ LoRA generation failed: {response.status_code}")
            print(f"   Error: {response.text}")

    except Exception as e:
        print(f"❌ LoRA generation error: {e}")

def test_unload_loras(base_url: str = "http://localhost:8000"):
    """Test LoRA unloading"""
    print("\n🔄 Testing LoRA unloading...")
    try:
        response = requests.post(f"{base_url}/unload_loras")
        if response.status_code == 200:
            print("✅ LoRA unloading successful!")
        else:
            print(f"❌ LoRA unloading failed: {response.status_code}")
    except Exception as e:
        print(f"❌ LoRA unloading error: {e}")

def run_all_tests(base_url: str = "http://localhost:8000", save_images: bool = False):
    """Run all tests"""
    print(f"🚀 Starting comprehensive test suite for {base_url}")
    print("=" * 60)

    test_health_check(base_url)
    test_basic_generation(base_url, save_images)
    test_lora_generation(base_url, save_images)
    test_unload_loras(base_url)

    print("=" * 60)
    print("✅ Test suite completed!")

def main():
    parser = argparse.ArgumentParser(description='Test Flux.D LoRA Chain endpoint')
    parser.add_argument('--url', default='http://localhost:8000',
                       help='Base URL of the endpoint (default: http://localhost:8000)')
    parser.add_argument('--save-images', action='store_true',
                       help='Save generated images to disk')
    parser.add_argument('--test', choices=['health', 'basic', 'lora', 'unload', 'all'],
                       default='all', help='Specific test to run')

    args = parser.parse_args()

    if args.test == 'health':
        test_health_check(args.url)
    elif args.test == 'basic':
        test_basic_generation(args.url, args.save_images)
    elif args.test == 'lora':
        test_lora_generation(args.url, args.save_images)
    elif args.test == 'unload':
        test_unload_loras(args.url)
    else:
        run_all_tests(args.url, args.save_images)

if __name__ == "__main__":
    main()
