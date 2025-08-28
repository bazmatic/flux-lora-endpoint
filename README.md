# Flux.D LoRA Chain Serverless Endpoint

A serverless endpoint on Runpod that hosts an image generation pipeline with Flux.D and supports chaining multiple LoRAs (Low-Rank Adaptations).

## Features

- **Flux.D Integration**: Uses the powerful Flux.1-dev model for high-quality image generation
- **LoRA Chaining**: Support for loading and chaining multiple LoRAs with customizable scales
- **Serverless Ready**: Optimized for Runpod serverless deployment
- **REST API**: Simple Flask-based API for image generation requests
- **Base64 Response**: Returns generated images as base64-encoded strings

## Quick Start

### Prerequisites

- Docker (for local testing)
- Runpod account (for deployment)
- Hugging Face account (for model access)

### Local Development

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Test the endpoint:
   ```bash
   curl -X POST http://localhost:8000/generate \
     -H "Content-Type: application/json" \
     -d '{"prompt": "A beautiful landscape"}'
   ```

### API Usage

#### Generate Image

**Endpoint**: `POST /generate`

**Request Body**:
```json
{
  "prompt": "A futuristic city at sunset",
  "loras": [
    {
      "path": "/path/to/lora1.safetensors",
      "scale": 0.8
    },
    {
      "path": "/path/to/lora2.safetensors",
      "scale": 0.6
    }
  ],
  "params": {
    "guidance_scale": 3.5,
    "num_inference_steps": 20,
    "height": 1024,
    "width": 1024
  }
}
```

**Response**:
```json
{
  "success": true,
  "image": "iVBORw0KGgoAAAANSUhEUgAA...",
  "format": "base64",
  "mime_type": "image/png"
}
```

#### Health Check

**Endpoint**: `GET /health`

Returns the service status and device information.

#### Unload LoRAs

**Endpoint**: `POST /unload_loras`

Unloads all currently loaded LoRAs from the pipeline.

### LoRA Configuration

LoRAs should be provided as safetensors files. Each LoRA configuration object should include:

- `path`: Absolute path to the LoRA safetensors file
- `scale`: Optional scaling factor (default: 1.0)

### Generation Parameters

- `guidance_scale`: Controls how closely the model follows the prompt (default: 3.5)
- `num_inference_steps`: Number of denoising steps (default: 20)
- `height`: Image height in pixels (default: 1024)
- `width`: Image width in pixels (default: 1024)
- `max_sequence_length`: Maximum prompt length (default: 256)

## Runpod Deployment

### 1. Build and Push Docker Image

```bash
# Build the Docker image
docker build -t flux-lora-endpoint .

# Tag and push to your registry
docker tag flux-lora-endpoint your-registry/flux-lora-endpoint:latest
docker push your-registry/flux-lora-endpoint:latest
```

### 2. Create Serverless Endpoint

1. Go to your Runpod dashboard
2. Navigate to Serverless > Endpoints
3. Click "Create Endpoint"
4. Configure:
   - **Name**: flux-lora-endpoint
   - **Container Image**: your-registry/flux-lora-endpoint:latest
   - **GPU Type**: A100 or similar (recommended for Flux.D)
   - **Min/Max Workers**: 0/1 (serverless)
   - **Idle Timeout**: 300 seconds
   - **Container Port**: 8000

### 3. Environment Variables

Set the following environment variables in your Runpod endpoint:

```bash
HF_TOKEN=your_huggingface_token
```

### 4. Add LoRA Files

Upload your LoRA safetensors files to the Runpod network storage and note their paths for use in API requests.

## Performance Optimization

### GPU Memory Management

- The pipeline uses `torch.bfloat16` on CUDA devices for memory efficiency
- Model weights are cached after first load
- LoRAs are fused into the model for better performance

### Cold Start Optimization

- Model loading happens on first request
- Subsequent requests reuse the loaded model
- Use serverless warm-up if supported by your plan

## Error Handling

The API includes comprehensive error handling for:

- Missing or invalid prompts
- LoRA file not found
- Model loading failures
- Generation errors
- Invalid parameters

All errors return appropriate HTTP status codes and descriptive messages.

## Examples

### Basic Image Generation

```bash
curl -X POST https://your-endpoint.runpod.net/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A serene mountain landscape"}'
```

### With Single LoRA

```bash
curl -X POST https://your-endpoint.runpod.net/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Portrait of a person",
    "loras": [
      {
        "path": "/runpod-volume/loras/realistic_portrait.safetensors",
        "scale": 0.8
      }
    ]
  }'
```

### With Multiple LoRAs

```bash
curl -X POST https://your-endpoint.runpod.net/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A cyberpunk character",
    "loras": [
      {
        "path": "/runpod-volume/loras/cyberpunk_style.safetensors",
        "scale": 0.7
      },
      {
        "path": "/runpod-volume/loras/character_anatomy.safetensors",
        "scale": 0.5
      }
    ],
    "params": {
      "guidance_scale": 4.0,
      "num_inference_steps": 25
    }
  }'
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce image resolution or use fewer LoRAs
2. **Model Download Slow**: Ensure good network connectivity for initial model download
3. **LoRA Loading Errors**: Verify LoRA file paths and formats
4. **Timeout Errors**: Increase endpoint timeout or reduce inference steps

### Logs

Check Runpod logs for detailed error information:
```bash
runpod logs your-endpoint-id
```

## LoRA Storage Setup (Baked-in Approach)

This project uses the **baked-in approach** where LoRAs are included directly in the Docker image.

### Setup Instructions

1. **Place your LoRA files:**
   ```bash
   # Copy your .safetensors files to the loras directory
   cp your-lora.safetensors loras/
   cp another-lora.safetensors loras/
   ```

2. **Build the Docker image:**
   ```bash
   docker build -t flux-lora-endpoint .
   ```

3. **Deploy to Runpod:**
   ```bash
   ./deploy.sh
   # Follow the prompts to push your image
   ```

### API Usage

#### **Simplified LoRA Specification**
You can now use just the filename - the API automatically looks in `/app/loras/`:

```json
{
  "prompt": "A beautiful landscape",
  "loras": [
    {
      "path": "your-lora",
      "scale": 0.8
    }
  ]
}
```

#### **Alternative Formats**
All of these work:
- `"path": "FemaleBaz"` (filename only)
- `"path": "FemaleBaz.safetensors"` (with extension)
- `"path": "/app/loras/FemaleBaz.safetensors"` (full path)

#### **List Available LoRAs**
```bash
curl https://your-endpoint.runpod.net/loras
```

#### **Complete Example**
```json
{
  "prompt": "A fantasy portrait with dramatic lighting",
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
    "guidance_scale": 4.0,
    "num_inference_steps": 25,
    "height": 1024,
    "width": 1024
  }
}
```

### Example Configurations

Check `loras/sample_configs.json` for example LoRA combinations and scale recommendations.

### Updating LoRAs

To update your LoRAs:
1. Replace files in the `loras/` directory
2. Rebuild the Docker image
3. Redeploy the endpoint

### Cloud Storage Options

For AWS S3, Google Cloud Storage, or similar:

1. **Install cloud CLI tools in Dockerfile**
2. **Download LoRAs at runtime** (slower)
3. **Or mount cloud storage** (if supported by Runpod)

## License

This project is open source and available under the MIT License.
