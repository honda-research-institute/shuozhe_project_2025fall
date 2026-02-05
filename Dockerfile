FROM nvcr.io/nvidia/pytorch:26.01-py3

# Set working directory
WORKDIR /workspace

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.6 8.9 9.0+PTX" \
    FORCE_CUDA=1 \
    HF_HUB_OFFLINE=0

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    vim \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Stage 1: Core scientific and HF packages
# Fixed: Uninstalling problematic 'apex' package that conflicts with transformers/trl
RUN pip uninstall -y apex && \
    pip install --no-cache-dir \
    packaging>=23.0 \
    einops>=0.8.0 \
    safetensors>=0.3.3 \
    sentencepiece>=0.1.99 \
    hf_transfer>=0.1.4 \
    "huggingface-hub[cli]>=0.19.2,<1.0" \
    datasets>=3.2.0 \
    transformers==4.48.2 \
    peft>=0.14.0 \
    accelerate>=1.2.1

# Stage 2: Training frameworks
RUN pip install --no-cache-dir \
    wandb>=0.19.1 \
    trl \
    deepspeed \
    git+https://github.com/bitsandbytes-foundation/bitsandbytes.git

# Stage 3: Specialized packages
RUN pip install --no-cache-dir \
    liger_kernel==0.5.2 \
    lighteval \
    math-verify==0.7.0

# Stage 4: vLLM (installed with --no-deps to prevent torch uninstallation)
RUN pip install --no-cache-dir --no-deps vllm==0.7.2 && \
    pip install --no-cache-dir \
    ray \
    psutil \
    msgpack \
    aiohttp \
    fastapi \
    uvicorn \
    pydantic \
    prometheus-client \
    typing-extensions || \
    echo "WARNING: vLLM installation failed, skipping..."

# Create workspace directory
RUN mkdir -p /workspace
WORKDIR /workspace

# Copy only the files needed for package installation
COPY setup.py setup.cfg requirements.txt README.md LICENSE ./
# Create a dummy src structure so pip install -e works during build
RUN mkdir -p src/open_r1 && touch src/open_r1/__init__.py
RUN pip install --no-cache-dir -e .

# The rest of the files (src, scripts, etc.) will be provided by 
# the volume mount at runtime. This prevents shadowed files.

# Create cache directories
RUN mkdir -p /workspace/.cache/huggingface \
    /workspace/.cache/torch \
    /workspace/outputs \
    /workspace/checkpoints && \
    chmod -R 777 /workspace/.cache /workspace/outputs /workspace/checkpoints

# Expose ports
EXPOSE 8888 6006 8000

CMD ["/bin/bash"]