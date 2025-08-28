#!/usr/bin/env python3
"""
Test script for different LoRA configurations
Run this against your deployed endpoint to test LoRA functionality
"""

import requests
import json
import base64
from PIL import Image
from io import BytesIO

def test_lora_combinations(endpoint_url: str):
    """Test different LoRA combinations"""

    test_configs = [
        {
            "name": "Single LoRA - Artistic Style",
            "config": {
                "prompt": "A portrait of a woman, highly detailed",
                "loras": [
                    {
                        "path": "/runpod-volume/loras/artistic_portrait_lora.safetensors",
                        "scale": 0.8
                    }
                ],
                "params": {
                    "guidance_scale": 4.0,
                    "num_inference_steps": 20,
                    "height": 1024,
                    "width": 1024
                }
            }
        },
        {
            "name": "Double LoRA - Style + Subject",
            "config": {
                "prompt": "A futuristic cityscape at night",
                "loras": [
                    {
                        "path": "/runpod-volume/loras/cyberpunk_style_lora.safetensors",
                        "scale": 0.7
                    },
                    {
                        "path": "/runpod-volume/loras/cityscape_details_lora.safetensors",
                        "scale": 0.5
                    }
                ],
                "params": {
                    "guidance_scale": 3.5,
                    "num_inference_steps": 25,
                    "height": 1024,
                    "width": 1024
                }
            }
        },
        {
            "name": "Triple LoRA - Character + Environment + Style",
            "config": {
                "prompt": "An elf warrior in a mystical forest",
                "loras": [
                    {
                        "path": "/runpod-volume/loras/elf_character_lora.safetensors",
                        "scale": 0.9
                    },
                    {
                        "path": "/runpod-volume/loras/fantasy_environment_lora.safetensors",
                        "scale": 0.6
                    },
                    {
                        "path": "/runpod-volume/loras/digital_art_style_lora.safetensors",
                        "scale": 0.4
                    }
                ],
                "params": {
                    "guidance_scale": 4.5,
                    "num_inference_steps": 30,
                    "height": 1024,
                    "width": 1024
                }
            }
        }
    ]

    for test in test_configs:
        print(f"\n🎨 Testing: {test['name']}")
        print("=" * 60)

        try:
            response = requests.post(
                f"{endpoint_url}/generate",
                json=test['config'],
                headers={"Content-Type": "application/json"},
                timeout=300  # 5 minute timeout
            )

            if response.status_code == 200:
                result = response.json()
                print("✅ Generation successful!"
                # Save the image
                image_data = base64.b64decode(result['image'])
                image = Image.open(BytesIO(image_data))

                filename = f"test_output_{test['name'].lower().replace(' ', '_').replace('-', '_')}.png"
                image.save(filename)
                print(f"💾 Image saved as {filename}")
                print(f"   Resolution: {image.size}")

            else:
                print(f"❌ Generation failed: {response.status_code}")
                print(f"   Error: {response.text}")

        except requests.exceptions.Timeout:
            print("⏰ Request timed out - LoRA loading or generation took too long")
        except Exception as e:
            print(f"❌ Error: {e}")

def test_lora_management(endpoint_url: str):
    """Test LoRA unloading functionality"""
    print("\n🔄 Testing LoRA management...")

    try:
        response = requests.post(f"{endpoint_url}/unload_loras")
        if response.status_code == 200:
            print("✅ LoRA unloading successful!")
        else:
            print(f"❌ LoRA unloading failed: {response.status_code}")
    except Exception as e:
        print(f"❌ LoRA management error: {e}")

def main():
    """Main test function"""
    endpoint_url = input("Enter your Runpod endpoint URL: ").strip()

    if not endpoint_url.startswith('http'):
        endpoint_url = f"https://{endpoint_url}"

    print(f"🚀 Testing LoRA functionality on: {endpoint_url}")
    print("=" * 60)

    # Test health first
    print("🩺 Checking endpoint health...")
    try:
        response = requests.get(f"{endpoint_url}/health")
        if response.status_code == 200:
            print("✅ Endpoint is healthy!")
            print(f"   Status: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Cannot connect to endpoint: {e}")
        return

    # Test LoRA configurations
    test_lora_combinations(endpoint_url)

    # Test LoRA management
    test_lora_management(endpoint_url)

    print("\n🎉 LoRA testing completed!")
    print("=" * 60)
    print("📁 Check the generated PNG files in your current directory")

if __name__ == "__main__":
    main()
