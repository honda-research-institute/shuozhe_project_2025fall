#!/bin/bash

# Docker build and run script for Open-R1

set -e

IMAGE_NAME="icmlgasp2026:latest"
CONTAINER_NAME="icmlgasp2026-container"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

print_usage() {
    echo "Usage: $0 [build|run|build-run|stop|clean]"
    echo ""
    echo "Commands:"
    echo "  build      - Build the Docker image"
    echo "  run        - Run the Docker container"
    echo "  build-run  - Build and run (default)"
    echo "  stop       - Stop running container"
    echo "  clean      - Remove container and image"
    echo ""
    echo "Examples:"
    echo "  $0              # Build and run"
    echo "  $0 build        # Only build"
    echo "  $0 run          # Only run"
}

build_image() {
    echo -e "${GREEN}Building Docker image: ${IMAGE_NAME}${NC}"
    docker build -t ${IMAGE_NAME} .
    echo -e "${GREEN}Build completed successfully!${NC}"
}

run_container() {
    echo -e "${GREEN}Running Docker container: ${CONTAINER_NAME}${NC}"
    
    # Load HF_TOKEN from .env or .env.example
    if [ -f .env ]; then
        echo -e "${GREEN}Loading HF_TOKEN from .env file${NC}"
        HF_TOKEN=$(grep '^HF_TOKEN=' .env | cut -d '=' -f2-)
    elif [ -f .env.example ]; then
        echo -e "${YELLOW}WARNING: .env not found. Checking .env.example for HF_TOKEN...${NC}"
        HF_TOKEN=$(grep '^HF_TOKEN=' .env.example | cut -d '=' -f2-)
        if [ "$HF_TOKEN" = "your_token_here" ] || [ -z "$HF_TOKEN" ]; then
             unset HF_TOKEN
        else
             echo -e "${GREEN}Found HF_TOKEN in .env.example.${NC}"
        fi
    fi

    if [ -z "$HF_TOKEN" ]; then
        echo -e "${YELLOW}WARNING: HF_TOKEN is not set. Access to restricted models may fail.${NC}"
    else
        echo -e "${GREEN}HF_TOKEN is set.${NC}"
    fi
    
    # Create HuggingFace cache directory if it doesn't exist
    mkdir -p ~/.cache/huggingface
    
    # Check if container already exists
    if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
        echo -e "${YELLOW}Removing existing container ${CONTAINER_NAME}${NC}"
        docker rm -f ${CONTAINER_NAME} >/dev/null
    fi

    # Run the container
    # -e HOME=/workspace: Ensures VS Code and other tools have a writable home
    # -e PYTHONPATH: Ensures your local src is always discoverable
    # -e BNB_CUDA_VERSION=121: Fallback for bitsandbytes on newer CUDA versions
    docker run --gpus all -it --rm \
        --name ${CONTAINER_NAME} \
        --user $(id -u):$(id -g) \
        --ipc=host \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        -e HF_TOKEN="${HF_TOKEN}" \
        -e BNB_CUDA_VERSION=121 \
        -e HOME=/workspace \
        -e PYTHONPATH=/workspace/src:/workspace \
        -v $(pwd):/workspace \
        -v ~/.cache/huggingface:/workspace/.cache/huggingface \
        -v /etc/passwd:/etc/passwd:ro \
        -v /etc/group:/etc/group:ro \
        -w /workspace \
        -p 8888:8888 \
        -p 6006:6006 \
        -p 8000:8000 \
        ${IMAGE_NAME}
}

stop_container() {
    echo -e "${YELLOW}Stopping container: ${CONTAINER_NAME}${NC}"
    docker stop ${CONTAINER_NAME} 2>/dev/null || echo "Container not running"
}

clean_all() {
    echo -e "${RED}Cleaning up Docker resources...${NC}"
    docker rm -f ${CONTAINER_NAME} 2>/dev/null || true
    docker rmi ${IMAGE_NAME} 2>/dev/null || true
    echo -e "${GREEN}Cleanup completed!${NC}"
}

# Main script logic
COMMAND=${1:-build-run}

case $COMMAND in
    build)
        build_image
        ;;
    run)
        run_container
        ;;
    build-run)
        build_image
        run_container
        ;;
    stop)
        stop_container
        ;;
    clean)
        clean_all
        ;;
    -h|--help|help)
        print_usage
        ;;
    *)
        echo -e "${RED}Unknown command: $COMMAND${NC}"
        print_usage
        exit 1
        ;;
esac
