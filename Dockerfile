# Use a build argument for the base image
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.01-py3
FROM ${BASE_IMAGE}

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# Set the working directory in the container
WORKDIR /app

# Install specific Python packages
# We pin specific versions to ensure compatibility with the PyTorch version in the 24.12 image
# and to prevent pip from upgrading the optimized NVIDIA-provided torch distribution.
# Using older, more stable versions that are known to work well together.
RUN pip install --no-cache-dir --upgrade-strategy only-if-needed \
    transformers==4.45.0 \
    peft==0.13.2 \
    datasets \
    trl==0.11.1

# Default command
CMD ["bash"]
