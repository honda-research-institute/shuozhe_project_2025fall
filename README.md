# Open-R1: Robust Reasoning through Group Relative Policy Optimization

A research implementation for training language models to perform robust mathematical and logical reasoning using **Group Relative Policy Optimization (GRPO)** with chain-of-thought (CoT) prompting.

Based on the paper: **"Learning Robust Reasoning through Adversarial Self-Play"** and inspired by [DeepSeekMath](https://huggingface.co/papers/2402.03300).

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Training Pipeline](#training-pipeline)
- [Configuration](#configuration)
- [Reward Functions](#reward-functions)
- [File Structure](#file-structure)
- [Advanced Features](#advanced-features)
- [Evaluation](#evaluation)
- [Troubleshooting](#troubleshooting)
- [Citation](#citation)

---

## 🎯 Overview

This project implements a two-stage training pipeline for developing reasoning models:

1. **Supervised Fine-Tuning (SFT)**: Train the model on structured reasoning demonstrations
2. **GRPO Training**: Optimize the model using reinforcement learning with multiple reward signals

The trained models learn to:
- Structure their reasoning within `<think>...</think>` tags
- Provide final answers in `<answer>...</answer>` tags
- Generate step-by-step mathematical reasoning
- Balance correctness, conciseness, and clarity

---

## ✨ Key Features

### Training Innovations
- **Multi-Objective Reward Learning**: Combines accuracy, format, length, and style rewards
- **Entropy-Based Exploration**: Encourages diverse reasoning paths
- **Adaptive Epsilon Clipping**: Dynamic policy update bounds
- **Token-Level Entropy Filtering**: Focuses learning on uncertain predictions
- **Multiple Divergence Types**: KL, Symmetrized KL, JS divergence options

### Performance Optimizations
- **vLLM Integration**: Fast parallel generation during training
- **Gradient Accumulation**: Train with limited GPU memory
- **Mixed Precision**: BF16 training support
- **Distributed Training**: Multi-GPU support via Accelerate

### Monitoring & Debugging
- **Weights & Biases Integration**: Real-time training visualization
- **Custom Metrics**: Track format accuracy, entropy, token accuracy
- **Interactive Completion Logging**: View model outputs during training

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   Training Pipeline                          │
└─────────────────────────────────────────────────────────────┘

Stage 1: Supervised Fine-Tuning (SFT)
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Base Model │ --> │  SFT Trainer │ --> │  SFT Model   │
│  (Qwen 1.5B) │     │   sft.py     │     │ (Checkpoint) │
└──────────────┘     └──────────────┘     └──────────────┘
                             │
                             │ Training Data:
                             │ <think>reasoning</think>
                             │ <answer>result</answer>
                             ▼

Stage 2: GRPO Reinforcement Learning
┌──────────────┐     ┌──────────────────────────────────────┐
│  SFT Model   │ --> │         GRPO Trainer                 │
│ (Checkpoint) │     │  • Policy Model (trainable)          │
└──────────────┘     │  • Reference Model (frozen)          │
                     │  • Reward Functions (multi-objective)│
                     │  • vLLM Generator (optional)         │
                     └──────────────────────────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │  For Each Training Step:        │
                     │  1. Generate N completions      │
                     │  2. Compute rewards             │
                     │  3. Calculate advantages        │
                     │  4. Update policy (clipped)     │
                     │  5. Log metrics                 │
                     └─────────────────────────────────┘
                                      │
                                      ▼
                     ┌─────────────────────────────────┐
                     │     Final Reasoning Model       │
                     └─────────────────────────────────┘
```

### Reward Function Pipeline

```
┌──────────────────────────────────────────────────────────────┐
│                    Completion Generated                       │
│   <think>Step 1: ...\nStep 2: ...</think>                   │
│   <answer>\boxed{42}</answer>                                │
└──────────────────────────────────────────────────────────────┘
                            │
            ┌───────────────┼───────────────┐
            │               │               │
            ▼               ▼               ▼
    ┌──────────────┐ ┌─────────────┐ ┌──────────────┐
    │   Format     │ │  Accuracy   │ │   Cosine     │
    │   Reward     │ │   Reward    │ │   Scaling    │
    │   (0 or 1)   │ │  (0 or 1)   │ │ (-0.5 to 1)  │
    └──────────────┘ └─────────────┘ └──────────────┘
            │               │               │
            └───────────────┼───────────────┘
                            │
                            ▼
                  ┌──────────────────┐
                  │  Weighted Sum    │
                  │  (configurable)  │
                  └──────────────────┘
                            │
                            ▼
                  ┌──────────────────┐
                  │  Final Reward    │
                  │  per Completion  │
                  └──────────────────┘
```

---

## 🔧 Installation

### Prerequisites
- Python 3.10+
- CUDA 12.1+ (for GPU training)
- 24GB+ GPU memory (for 1.5B models with vLLM)

### Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd shuozhe_project_2025fall

# Create virtual environment
conda create -n open-r1 python=3.10
conda activate open-r1

# Install dependencies
pip install -e .

# Optional: Install flash-attention for faster training
pip install flash-attn --no-build-isolation

# Optional: For code execution rewards
pip install e2b-code-interpreter
# Add E2B_API_KEY to .env file
```

### Verify Installation

```bash
python -c "import torch; print(torch.cuda.is_available())"
python -c "import vllm; print('vLLM OK')"
python -c "import transformers; print(transformers.__version__)"
```

---

## 🚀 Quick Start

### 1. Supervised Fine-Tuning

```bash
# Train on reasoning demonstrations
accelerate launch --config_file recipes/accelerate_configs/zero3.yaml \
    src/open_r1/sft.py \
    --model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
    --dataset_name HuggingFaceH4/Bespoke-Stratos-17k \
    --learning_rate 2.0e-5 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --bf16 \
    --output_dir data/Qwen2.5-1.5B-SFT
```

### 2. GRPO Training

```bash
# Fine-tune with reinforcement learning
accelerate launch --config_file recipes/accelerate_configs/zero3.yaml \
    src/open_r1/grpo.py \
    recipes/grpo.yaml
```

### 3. Inference

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("data/OpenRS-GRPO")
tokenizer = AutoTokenizer.from_pretrained("data/OpenRS-GRPO")

prompt = "Solve: What is the derivative of x^2 + 3x + 2?"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0]))
```

Expected output:
```
<think>
Step 1: Apply the power rule to each term
- d/dx(x^2) = 2x
- d/dx(3x) = 3
- d/dx(2) = 0

Step 2: Combine the derivatives
2x + 3
</think>
<answer>\boxed{2x + 3}</answer>
```

---

## 🔄 Training Pipeline

### Stage 1: Supervised Fine-Tuning (SFT)

**Purpose**: Initialize the model with structured reasoning patterns

**Input Data Format**:
```json
{
  "messages": [
    {"role": "system", "content": "A conversation between User and Assistant..."},
    {"role": "user", "content": "What is 5 + 3?"},
    {"role": "assistant", "content": "<think>Adding 5 and 3...</think><answer>\\boxed{8}</answer>"}
  ]
}
```

**Training Script**: `src/open_r1/sft.py`

**Key Parameters**:
- `learning_rate`: 2e-5 (higher than typical fine-tuning)
- `num_train_epochs`: 1-3 epochs
- `packing`: Efficient sequence packing
- `max_seq_length`: 4096 tokens

**Metrics Tracked**:
- Token accuracy
- Format compliance rate
- Response entropy (diversity)
- Prediction length

### Stage 2: GRPO Reinforcement Learning

**Purpose**: Optimize for correctness, efficiency, and style

**Algorithm**: Group Relative Policy Optimization
1. Generate `N` completions per prompt (default: 6)
2. Compute rewards for each completion
3. Group-wise advantage normalization
4. Clipped policy gradient update

**Training Script**: `src/open_r1/grpo.py`

**Key Parameters**:
```yaml
num_generations: 6              # Completions per prompt
temperature: 0.7                # Sampling diversity
max_completion_length: 3584     # Max tokens per response
learning_rate: 1.0e-06          # Lower LR for stability
epsilon: 0.2                    # Clipping range
beta: 0.1                       # KL penalty coefficient
```

**Loss Function**:
```
L = -E[min(ratio * A, clip(ratio, 1-ε, 1+ε) * A)] - β * D_KL(π || π_ref) + α * H(π)

where:
- ratio = π_θ(a|s) / π_ref(a|s)
- A = normalized advantage
- ε = epsilon clipping bound
- β = KL divergence coefficient
- α = entropy bonus coefficient
- H(π) = entropy of policy
```

---

## ⚙️ Configuration

### Training Configuration Files

**Location**: `recipes/`

#### `grpo.yaml` - Main GRPO Config

```yaml
# Model
model_name_or_path: deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
torch_dtype: bfloat16
attn_implementation: flash_attention_2

# Data
dataset_name: knoveleng/open-rs
system_prompt: "A conversation between User and Assistant..."

# Training
learning_rate: 1.0e-06
num_generations: 6              # Completions per prompt
temperature: 0.7
max_steps: 500
per_device_train_batch_size: 6
gradient_accumulation_steps: 4

# Rewards
reward_funcs:
  - format                      # Structure compliance
  - cosine                      # Length-aware quality
  - accuracy                    # Mathematical correctness
reward_weights:
  - 1.0                         # Format weight
  - 2.0                         # Cosine weight
  # (accuracy implicitly weighted as 1.0)

# Advanced
entropy_coeff: 0.0              # Exploration bonus
divergence_type: "kl"           # or "skl", "js"
epsilon: 0.2                    # Clipping range
beta: 0.1                       # KL penalty
```

### Accelerate Configs

**Location**: `recipes/accelerate_configs/`

- `zero3.yaml`: DeepSpeed ZeRO-3 (multi-GPU)
- `zero2.yaml`: DeepSpeed ZeRO-2 (less memory)
- `fsdp.yaml`: Fully Sharded Data Parallel
- `ddp.yaml`: Distributed Data Parallel

---

## 🎁 Reward Functions

All reward functions are defined in `src/open_r1/rewards.py`

### 1. Accuracy Reward (`accuracy_reward`)

**Purpose**: Verify mathematical correctness

**Implementation**: Uses `math-verify` library for symbolic comparison

**Example**:
```python
Completion: <answer>\boxed{42}</answer>
Ground Truth: 42
Reward: 1.0 ✓

Completion: <answer>\boxed{43}</answer>
Ground Truth: 42
Reward: 0.0 ✗
```

**Features**:
- LaTeX parsing with normalization
- Symbolic math verification
- Handles equivalent forms (e.g., `1/2` = `0.5`)

### 2. Format Reward (`format_reward`)

**Purpose**: Enforce structured output

**Pattern**: `<think>...</think>\n<answer>...</answer>`

**Reward**:
- 1.0: Correct format with exactly one `</think>` tag
- 0.0: Missing or malformed tags

### 3. Tag Count Reward (`tag_count_reward`)

**Purpose**: Ensure single reasoning block

**Scoring**:
- +0.5: One `<think>` tag
- +0.5: One `</think>` tag
- Max: 1.0

### 4. Cosine Scaled Reward (`get_cosine_scaled_reward`)

**Purpose**: Balance length vs. quality

**Parameters**:
```python
min_value_correct: 0.5    # Shortest correct answer
max_value_correct: 1.0    # Longest correct answer
min_value_wrong: 0.0      # Longest incorrect
max_value_wrong: -0.5     # Shortest incorrect
max_len: 1000             # Scaling threshold
```

**Formula**:
```python
progress = len(completion) / max_len
cosine = cos(progress * π)
reward = min_value + 0.5 * (max_value - min_value) * (1 + cosine)
```

**Effect**:
- Shorter correct answers → higher reward
- Longer incorrect answers → less penalty

### 5. Length Reward (`len_reward`)

**Purpose**: Encourage token efficiency (from Kimi 1.5)

**Formula**:
```python
λ = 0.5 - (len - min_len) / (max_len - min_len)

If correct: reward = λ
If incorrect: reward = min(0, λ)
```

### 6. Repetition Penalty (`get_repetition_penalty_reward`)

**Purpose**: Penalize repeated n-grams

**Parameters**:
```python
ngram_size: 3             # Detect trigrams
max_penalty: -1.0         # Maximum negative reward
```

**Calculation**:
```python
unique_ngrams = count_unique_ngrams(text)
total_ngrams = count_total_ngrams(text)
scaling = 1 - (unique_ngrams / total_ngrams)
reward = scaling * max_penalty
```

### 7. Reasoning Steps Reward (`reasoning_steps_reward`)

**Purpose**: Encourage step-by-step thinking

**Patterns Detected**:
- `Step 1:`, `Step 2:`, ...
- Numbered lists: `1.`, `2.`, ...
- Bullet points: `- ` or `* `
- Transition words: "First,", "Next,", "Finally,"

**Reward**:
```python
step_count = count_reasoning_steps(completion)
reward = min(1.0, step_count / 3)  # Normalize by 3 steps
```

### 8. Code Reward (`code_reward`)

**Purpose**: Validate code execution

**Requirements**: E2B API key in `.env`

**Process**:
1. Extract code from ` ```python...``` ` blocks
2. Run in isolated sandbox
3. Execute test cases
4. Return success rate

**Example**:
```python
Prompt: "Write a function to add two numbers"
Completion: 
  ```python
  def add(a, b):
      return a + b
  ```
Test Cases: [{"input": "2 3", "output": "5"}]
Reward: 1.0 (if all tests pass)
```

### Custom Reward Functions

Add your own in `rewards.py`:

```python
def custom_reward(completions, **kwargs):
    """
    Custom reward function.
    
    Args:
        completions: List of [{"role": "assistant", "content": "..."}]
        **kwargs: Additional data (solution, problem, etc.)
    
    Returns:
        List of float rewards
    """
    contents = [completion[0]["content"] for completion in completions]
    rewards = []
    for content in contents:
        # Your logic here
        reward = your_scoring_function(content)
        rewards.append(reward)
    return rewards
```

Register in `grpo.py`:
```python
REWARD_FUNCS_REGISTRY = {
    "custom": custom_reward,
    # ... existing rewards
}
```

Use in config:
```yaml
reward_funcs:
  - custom
reward_weights:
  - 1.5
```

---

## 📂 File Structure

```
shuozhe_project_2025fall/
│
├── src/open_r1/                    # Main source code
│   ├── grpo.py                     # GRPO training entry point
│   ├── sft.py                      # Supervised fine-tuning
│   ├── x_grpo_trainer.py           # Custom GRPO trainer implementation
│   ├── CustomSFTTrainer.py         # Custom SFT trainer with metrics
│   ├── configs.py                  # Configuration dataclasses
│   ├── rewards.py                  # Reward function library
│   ├── generate.py                 # Inference utilities
│   ├── evaluate.py                 # Evaluation scripts
│   │
│   └── utils/                      # Helper modules
│       ├── callbacks.py            # Training callbacks
│       ├── evaluation.py           # Benchmark evaluation
│       ├── model_utils.py          # Model loading helpers
│       └── wandb_logging.py        # W&B integration
│
├── recipes/                        # Training configurations
│   ├── grpo.yaml                   # Main GRPO config
│   ├── grpo_base.yaml              # Base GRPO config
│   ├── data_cleaner.yaml           # Data preprocessing
│   │
│   └── accelerate_configs/         # Multi-GPU configs
│       ├── zero3.yaml              # DeepSpeed ZeRO-3
│       ├── zero2.yaml              # DeepSpeed ZeRO-2
│       ├── fsdp.yaml               # FSDP config
│       └── ddp.yaml                # DDP config
│
├── scripts/                        # Convenience scripts
│   ├── run_grpo_vllm.sh           # GRPO with vLLM
│   ├── run_grpo_base.sh           # Basic GRPO
│   ├── sft.sh                      # SFT training
│   └── eval.sh                     # Evaluation
│
├── eval/                           # Evaluation notebooks
│   ├── checkpoint_chat.ipynb       # Interactive testing
│   ├── generate_answer.ipynb       # Batch generation
│   └── get_entropy.ipynb           # Entropy analysis
│
├── backup/                         # Archived files
│   ├── config.yaml
│   └── trainer.py                  # Old trainer version
│
├── requirements.txt                # Dependencies
├── setup.py                        # Package setup
└── README.md                       # This file
```

### Key Files Explained

#### `src/open_r1/grpo.py` (286 lines)
- **Entry point** for GRPO training
- Loads dataset, tokenizer, model
- Configures reward functions
- Initializes trainer and runs training loop

#### `src/open_r1/x_grpo_trainer.py` (1404 lines)
- **Core GRPO algorithm** implementation
- Extends HuggingFace `Trainer`
- Implements:
  - Multi-generation sampling
  - Reward computation
  - Advantage normalization
  - Clipped policy gradient updates
  - Entropy bonuses
  - KL divergence penalties

#### `src/open_r1/rewards.py` (523 lines)
- **All reward functions**
- Math verification
- Format checking
- Length scaling
- Code execution

#### `src/open_r1/CustomSFTTrainer.py` (200 lines)
- **Extended SFT trainer**
- Adds custom metrics:
  - Format accuracy
  - Token entropy
  - Response length
- Interactive W&B logging

---

## 🚀 Advanced Features

### 1. Entropy-Based Exploration

**Purpose**: Encourage diverse reasoning strategies

**Configuration**:
```yaml
entropy_coeff: 0.01  # Entropy bonus coefficient
```

**Effect**: Added to loss function:
```python
loss = policy_loss - entropy_coeff * entropy(policy)
```

**Benefits**:
- Prevents premature convergence
- Discovers multiple solution paths
- Improves robustness

### 2. Token-Level Entropy Filtering

**Purpose**: Focus learning on uncertain predictions

**Configuration**:
```yaml
token_entropy_percentile_threshold: 0.5  # Only update top 50% uncertain tokens
```

**Implementation**:
```python
entropy = compute_token_entropy(logits)
threshold = percentile(entropy, 50)
mask = entropy > threshold
loss = loss * mask  # Only backprop through uncertain tokens
```

### 3. Adaptive Epsilon Clipping

**Purpose**: Dynamic policy update bounds

**Configuration**:
```yaml
epsilon_low: 0.1   # Conservative clipping
epsilon_high: 0.3  # Aggressive clipping
```

**Adaptive Logic**:
```python
if reward_improvement > target:
    epsilon = epsilon_high  # Allow larger updates
else:
    epsilon = epsilon_low   # Be conservative
```

### 4. Symmetrized KL Divergence

**Purpose**: Balanced policy regularization

**Configuration**:
```yaml
divergence_type: "skl"  # Symmetrized KL
skl_alpha: 0.8          # Interpolation weight
```

**Formula**:
```python
π_mixed = alpha * π + (1 - alpha) * π_ref
D_SKL = D_KL(π || π_mixed) + D_KL(π_ref || π_mixed)
```

**Benefits**:
- More stable than standard KL
- Prevents policy collapse
- Better explores policy space

### 5. vLLM Integration

**Purpose**: 10-20x faster generation

**Configuration**:
```yaml
use_vllm: true
vllm_device: auto                    # GPU assignment
vllm_gpu_memory_utilization: 0.7     # Memory fraction
vllm_max_model_len: 4608             # Max sequence length
vllm_enable_prefix_caching: true     # Cache prompts
```

**Setup**:
```bash
pip install vllm==0.7.2
```

**Benefits**:
- Paged attention
- Continuous batching
- Prefix caching (reuse prompt KV cache)

### 6. Gradient Accumulation with Buffer Reuse

**Purpose**: Train with limited memory

**Implementation**:
Generates completions once, reuses across `num_iterations` updates

```python
# Generate completions
completions = generate(prompts)  # Expensive

# Reuse for multiple updates
for iteration in range(num_iterations):
    loss = compute_loss(completions)  # Cheap
    loss.backward()
```

**Configuration**:
```yaml
gradient_accumulation_steps: 4  # Accumulate across 4 batches
num_iterations: 2               # Reuse generations twice
```

---

## 📊 Evaluation

### Benchmark Evaluation

**Supported Benchmarks**:
- GSM8K (grade school math)
- MATH (competition math)
- Custom reasoning tasks

**Run Evaluation**:
```bash
python src/open_r1/evaluate.py \
    --model_path data/OpenRS-GRPO \
    --benchmark gsm8k \
    --output_file results.json
```

### Interactive Testing

**Jupyter Notebooks** in `eval/`:

1. **`checkpoint_chat.ipynb`**: Chat with your model
2. **`generate_answer.ipynb`**: Batch generation
3. **`get_entropy.ipynb`**: Analyze token uncertainty

### Custom Evaluation

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("data/OpenRS-GRPO")
tokenizer = AutoTokenizer.from_pretrained("data/OpenRS-GRPO")

test_problems = [
    "What is the integral of x^2?",
    "Solve for x: 2x + 5 = 13",
]

for problem in test_problems:
    inputs = tokenizer(problem, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=512)
    print(tokenizer.decode(outputs[0]))
```

---

## 🐛 Troubleshooting

### Common Issues

#### 1. Out of Memory (OOM)

**Symptoms**: CUDA OOM during training

**Solutions**:
```yaml
# Reduce batch size
per_device_train_batch_size: 2  # Instead of 6

# Increase gradient accumulation
gradient_accumulation_steps: 8  # Instead of 4

# Reduce generation count
num_generations: 4  # Instead of 6

# Use gradient checkpointing
gradient_checkpointing: true

# Lower vLLM memory usage
vllm_gpu_memory_utilization: 0.5  # Instead of 0.7
```

#### 2. vLLM Initialization Fails

**Error**: `The requested device for vllm (cuda:X) is not available`

**Solution**: Reserve a GPU for vLLM
```bash
# Train on 3 GPUs, vLLM on 4th
accelerate launch --num_processes 3 src/open_r1/grpo.py
```

Or disable vLLM:
```yaml
use_vllm: false  # Use transformers generation
```

#### 3. Reward Function Errors

**Error**: `Failed to parse gold solution`

**Cause**: Invalid LaTeX in ground truth

**Solution**: Check dataset format
```python
# Ensure ground truth is parseable
from math_verify import parse, LatexExtractionConfig

solution = "\\boxed{42}"
parsed = parse(solution, extraction_config=[LatexExtractionConfig()])
print(parsed)  # Should output parsed result
```

#### 4. Format Accuracy = 0

**Cause**: Model not generating tags

**Solutions**:
1. Check system prompt includes tag instructions
2. Increase format reward weight
3. Run SFT stage longer
4. Verify training data has correct format

#### 5. Training Hangs

**Symptoms**: No progress after initialization

**Solutions**:
```bash
# Check process synchronization
export NCCL_DEBUG=INFO  # Debug distributed training

# Disable vLLM prefix caching
vllm_enable_prefix_caching: false

# Use different accelerate config
accelerate launch --config_file recipes/accelerate_configs/ddp.yaml
```

### Debug Mode

**Enable verbose logging**:
```yaml
log_level: debug
logging_first_step: true
logging_steps: 1
```

**Check GPU usage**:
```bash
watch -n 1 nvidia-smi
```

**Monitor training**:
```python
# In training script
import wandb
wandb.init(project="open-r1-debug")
```

---

## 📚 Citation

If you use this code, please cite:

```bibtex
@article{openr1,
  title={Learning Robust Reasoning through Adversarial Self-Play},
  author={Your Authors},
  journal={arXiv preprint},
  year={2025}
}

@article{deepseekmathRL,
  title={DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models},
  author={Shao, Zhihong and others},
  journal={arXiv preprint arXiv:2402.03300},
  year={2024}
}
```

---

## 🤝 Contributing

We welcome contributions! Areas for improvement:

1. **New Reward Functions**: Diversity, creativity, logical consistency
2. **Benchmark Support**: More evaluation datasets
3. **Optimization**: Memory efficiency, training speed
4. **Documentation**: Tutorials, examples

---

## 📄 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- **HuggingFace TRL**: GRPO implementation foundation
- **DeepSeek**: GRPO algorithm inspiration
- **vLLM Team**: Fast inference engine
- **OpenAI**: Chain-of-thought research

---

## 📞 Contact

For questions or issues:
- Open a GitHub issue
- Check existing discussions

**Happy Training! 🚀**
