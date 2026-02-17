# Shuozhe Project 2025 Fall

This repository contains code and configurations for fine-tuning language models using LoRA (Low-Rank Adaptation).

## Docker Setup

### Workstation Configuration

The `Dockerfile` in this repository is specifically configured for **workstation deployment** with NVIDIA GPUs.

**Base Image:** NVIDIA PyTorch 24.12 (x86_64/ARM64 auto-detected)

**Key Features:**
- Automatic architecture detection (x86_64 vs ARM64/Jetson)
- Pre-installed libraries: `transformers`, `peft`, `datasets`, `trl`
- Optimized for NVIDIA A6000 GPUs (3-4 GPU setup)
- Persistent Hugging Face model cache
- Multi-GPU support via model parallelism

### Building and Running

```bash
./run_docker.sh
```

This script will:
1. Detect your system architecture
2. Build the Docker image with appropriate base image
3. Launch the container with GPU support and persistent storage

### Requirements

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU with CUDA support
- At least 48GB GPU memory for 8B models
- 144GB+ total VRAM for 70B models (3-4 GPUs)

## Training Scripts

### Llama 3.1 8B LoRA Fine-tuning

Fine-tune Llama 3.1 8B on the Alpaca dataset:

```bash
python Llama3_8BIn_LoRA_finetuning.py
```

**Default Configuration:**
- Model: `meta-llama/Llama-3.1-8B-Instruct`
- Batch size: 2 per device
- Sequence length: 1024
- LoRA rank: 8
- Multi-GPU: Enabled via `device_map="auto"`

**Custom Training:**
```bash
python Llama3_8BIn_LoRA_finetuning.py \
    --model_name meta-llama/Llama-3.1-70B-Instruct \
    --batch_size 1 \
    --seq_length 512 \
    --lora_rank 16
```

## GPU Memory Guidelines

| Model | GPUs | Batch Size | Seq Length | Status |
|-------|------|------------|------------|--------|
| 1B | 1 | 4 | 2048 | ✅ Easy |
| 8B | 1-3 | 2 | 1024 | ✅ Comfortable |
| 70B | 3 | 1 | 512 | ✅ Tight |
| 70B | 4 | 2 | 1024 | ✅ Comfortable |

## Features

- **Automatic Multi-GPU Distribution**: Model layers are automatically sharded across available GPUs
- **Gradient Checkpointing**: Enabled by default to reduce memory usage
- **Persistent Model Cache**: Downloaded models are saved to `~/.cache/huggingface` on the host
- **Optimized for LoRA**: Only trains adapter weights, significantly reducing memory requirements

## License

See [LICENSE](LICENSE) file for details.
