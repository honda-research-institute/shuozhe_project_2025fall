#!/bin/bash

# Define image name
IMAGE_NAME="icmlgasp2026:latest"

# Detect architecture and set appropriate base image
ARCH=$(uname -m)
if [ "$ARCH" == "aarch64" ] || [ "$ARCH" == "arm64" ]; then
    # Use -igpu version for ARM-based systems like NVIDIA Jetson or Grace Hopper
    BASE_IMAGE="nvcr.io/nvidia/pytorch:24.12-py3-igpu"
    echo "Detected ARM64 architecture. Using base image: $BASE_IMAGE"
else
    # Use standard version for x86_64 workstations/servers
    BASE_IMAGE="nvcr.io/nvidia/pytorch:24.12-py3"
    echo "Detected x86_64 architecture. Using base image: $BASE_IMAGE"
fi

# Build the Docker image
echo "Building Docker image: $IMAGE_NAME..."
docker build --build-arg BASE_IMAGE="$BASE_IMAGE" -t "$IMAGE_NAME" .

# Create a persistent Hugging Face cache directory on the host if it doesn't exist
mkdir -p "$HOME/.cache/huggingface"

# Run the Docker container
# --gpus all: enable GPU support
# --ipc=host: use host's shared memory (removes 64MB limit)
# --ulimit memlock=-1: allow the container to lock unlimited memory (crucial for NCCL/DeepSpeed)
# --ulimit stack=67108864: increase stack size to avoid overflow in deep recursion
# -v "$HOME/.cache/huggingface:/root/.cache/huggingface": persist model downloads
# --rm: remove container after exit
# -it: interactive terminal
echo "Running Docker container..."
docker run --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    --rm \
    -it \
    -v "$(pwd):/app" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -e HF_HOME="/root/.cache/huggingface" \
    "$IMAGE_NAME"
