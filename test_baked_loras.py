#!/usr/bin/env python3
"""
Test script for baked-in LoRAs
This script tests LoRA functionality when LoRAs are included in the Docker image
"""

import requests
import json
import base64
from PIL import Image
from io import BytesIO
import os

def list_available_loras():
    """List LoRA files that should be available in the container"""
    print("📁 Available LoRA files in loras/ directory:")
    lora_dir = "/Users/barryearsman/projects/personal/lora-endpoint/loras"

    if os.path.exists(lora_dir):
        lora_files = [f for f in os.listdir(lora_dir) if f.endswith('.safetensors')]
        if lora_files:
            for lora_file in lora_files:
                print(f"   • {lora_file}")
        else:
            print("   ⚠️  No .safetensors files found in loras/ directory")
            print("   💡 Place your LoRA files here before building the Docker image")
    else:
        print("   ❌ loras/ directory not found")

def test_baked_loras(endpoint_url: str):
    """Test LoRA functionality with baked-in LoRAs"""

    # Check what LoRAs are available locally
    list_available_loras()
    print()

    # List available LoRAs on the endpoint
    print("📋 Checking available LoRAs on endpoint...")
    try:
        response = requests.get(f"{endpoint_url}/loras", timeout=10)
        if response.status_code == 200:
            lora_data = response.json()
            print(f"✅ Endpoint has {lora_data['count']} LoRAs available:")
            for lora in lora_data['available_loras']:
                print(f"   • {lora}")
        else:
            print(f"❌ Could not fetch LoRA list: {response.status_code}")
    except Exception as e:
        print(f"❌ Error fetching LoRA list: {e}")
    print()

    # Basic test configurations - now using simplified API
    test_configs = [
        {
            "name": "Basic Generation (No LoRA)",
            "config": {
                "prompt": "A beautiful sunset over mountains, photorealistic style",
                "params": {
                    "guidance_scale": 3.5,
                    "num_inference_steps": 15,
                    "height": 512,
                    "width": 512
                }
            }
        },
        {
            "name": "Single Baked LoRA (Simplified API)",
            "config": {
                "prompt": "A portrait with artistic enhancement",
                "loras": [
                    {
                        "path": "FemaleBaz",
                        "scale": 0.9
                    }
                ],
                "params": {
                    "guidance_scale": 4.0,
                    "num_inference_steps": 20,
                    "height": 512,
                    "width": 512
                }
            }
        },
        {
            "name": "Multiple Baked LoRAs (Simplified API)",
            "config": {
                "prompt": "A fantasy character in a detailed environment",
                "loras": [
                    {
                        "path": "FemaleBaz",
                        "scale": 0.9
                    },
                    {
                        "path": "fantasy_style",
                        "scale": 0.6
                    }
                ],
                "params": {
                    "guidance_scale": 4.5,
                    "num_inference_steps": 25,
                    "height": 512,
                    "width": 512
                }
            }
        }
    ]

    for test in test_configs:
        print(f"🎨 Testing: {test['name']}")
        print("=" * 60)

        try:
            response = requests.post(
                f"{endpoint_url}/generate",
                json=test['config'],
                headers={"Content-Type": "application/json"},
                timeout=300
            )

            if response.status_code == 200:
                result = response.json()
                print("✅ Generation successful!"
                # Save the image
                image_data = base64.b64decode(result['image'])
                image = Image.open(BytesIO(image_data))

                filename = f"test_baked_{test['name'].lower().replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')}.png"
                image.save(filename)
                print(f"💾 Image saved as {filename}")
                print(f"   Resolution: {image.size}")

            else:
                print(f"❌ Generation failed: {response.status_code}")
                print(f"   Error: {response.text}")

        except requests.exceptions.Timeout:
            print("⏰ Request timed out - generation took too long")
        except Exception as e:
            print(f"❌ Error: {e}")

        print()

def main():
    """Main test function"""
    print("🚀 Testing Baked-in LoRA Setup")
    print("=" * 60)

    endpoint_url = input("Enter your Runpod endpoint URL: ").strip()

    if not endpoint_url.startswith('http'):
        endpoint_url = f"https://{endpoint_url}"

    print(f"🔗 Testing endpoint: {endpoint_url}")
    print()

    # Test health first
    print("🩺 Checking endpoint health...")
    try:
        response = requests.get(f"{endpoint_url}/health", timeout=10)
        if response.status_code == 200:
            print("✅ Endpoint is healthy!")
            print(f"   Status: {response.json()}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Cannot connect to endpoint: {e}")
        print("💡 Make sure your endpoint is deployed and accessible")
        return

    # Test LoRA functionality
    test_baked_loras(endpoint_url)

    print("\n🎉 Baked-in LoRA testing completed!")
    print("=" * 60)
    print("📁 Check the generated PNG files in your current directory")
    print("💡 Remember to update your LoRA paths in the API calls to match your actual filenames")

if __name__ == "__main__":
    main()
