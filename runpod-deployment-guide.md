# Runpod Deployment Guide

## Step 1: Upload Your Code
- Go to [Runpod Dashboard](https://www.runpod.io/dashboard)
- Navigate to **Serverless > Custom Endpoints**
- Click **"Create Custom Endpoint"**
- Upload the `flux-lora-endpoint.tar.gz` file

## Step 2: Configure Build Settings
- **Base Image**: `python:3.11-slim`
- **Build Commands**:
  ```bash
  apt-get update && apt-get install -y git
  pip install -r requirements.txt
  ```
- **Start Command**: `gunicorn --bind 0.0.0.0:8000 --workers 1 --timeout 120 app:app`

## Step 3: Configure Endpoint
- **Name**: `flux-lora-endpoint`
- **GPU Type**: `RTX A5000` (minimum 16GB VRAM)
- **Min Workers**: 0
- **Max Workers**: 1
- **Idle Timeout**: 300 seconds
- **Execution Timeout**: 600 seconds

## Step 4: Environment Variables
- **HF_TOKEN**: `your_huggingface_token_here`
- **PYTORCH_CUDA_ALLOC_CONF**: `max_split_size_mb:512`

## Step 5: Deploy & Test
1. Click **Deploy**
2. Wait for build to complete (5-10 minutes)
3. Test endpoints:
   ```bash
   curl https://your-endpoint-id.runpod.net/health
   curl https://your-endpoint-id.runpod.net/loras
   ```

## Step 6: Generate Images
```bash
curl -X POST https://your-endpoint-id.runpod.net/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A beautiful portrait",
    "loras": [{"path": "FemaleBaz", "scale": 0.9}]
  }'
```
