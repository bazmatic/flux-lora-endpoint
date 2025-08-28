# LoRAs Directory

Place your LoRA (Low-Rank Adaptation) files here. These should be `.safetensors` files.

## File Structure
```
/app/loras/
├── your_first_lora.safetensors
├── artistic_style_lora.safetensors
├── character_lora.safetensors
└── README.md (this file)
```

## Usage in API
When you call the generation endpoint, use paths starting with `/app/loras/`:

```json
{
  "prompt": "A beautiful landscape",
  "loras": [
    {
      "path": "/app/loras/your_first_lora.safetensors",
      "scale": 0.8
    }
  ]
}
```

## Notes
- Only `.safetensors` files are supported
- Files are copied into the Docker image at build time
- To update LoRAs, you'll need to rebuild and redeploy the Docker image
- Maximum file size per LoRA is typically limited by Docker build context
