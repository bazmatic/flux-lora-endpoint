#!/bin/bash

# Flux.D LoRA Chain Endpoint Deployment Script
# This script helps deploy the endpoint to Runpod

set -e

echo "🚀 Flux.D LoRA Chain Endpoint Deployment"
echo "======================================="

# Check if Docker is available
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed or not in PATH"
    exit 1
fi

# Build the Docker image
echo "📦 Building Docker image..."
docker build -t flux-lora-endpoint .

# Get registry information from user
read -p "Enter your container registry (e.g., your-registry.com/flux-lora-endpoint): " registry
read -p "Enter your registry username: " username
read -s -p "Enter your registry password: " password
echo ""

# Tag and push the image
echo "🏷️  Tagging image..."
docker tag flux-lora-endpoint:latest $registry:latest

echo "📤 Pushing to registry..."
echo $password | docker login --username $username --password-stdin $(echo $registry | cut -d'/' -f1)
docker push $registry:latest

echo "✅ Docker image pushed successfully!"
echo ""
echo "📋 Next steps:"
echo "1. Go to your Runpod dashboard"
echo "2. Navigate to Serverless > Endpoints"
echo "3. Click 'Create Endpoint'"
echo "4. Use the following settings:"
echo "   - Container Image: $registry:latest"
echo "   - GPU Type: A100 or RTX 3090 (recommended)"
echo "   - Min/Max Workers: 0/1"
echo "   - Container Port: 8000"
echo "   - Idle Timeout: 300 seconds"
echo "   - Execution Timeout: 600 seconds"
echo ""
echo "5. Set environment variables:"
echo "   - HF_TOKEN: your_huggingface_token"
echo "   - PYTORCH_CUDA_ALLOC_CONF: max_split_size_mb:512"
echo ""
echo "6. Upload your LoRA files to Runpod network storage"
echo ""
echo "🎉 Deployment preparation complete!"
