# MLX Stage 4 Training Guide

## Overview

This guide explains how to run the MLX-based Stage 4 training on a larger machine. The MLX implementation uses Apple's MLX framework for optimal performance on Apple Silicon (M-series chips), but requires significant memory resources.

## System Requirements

### Minimum Requirements
- **CPU/GPU:** Apple Silicon (M1 Pro/Max, M2 Pro/Max, M3 Pro/Max or higher)
- **Unified Memory:** **64GB minimum** (128GB recommended)
  - The training loads 3 instances of Qwen2.5-3B (~18-24GB base models)
  - Peak memory during training: 30-40GB
  - System overhead: 10-15GB
- **Storage:** 20GB free space for models and checkpoints
- **OS:** macOS 13.0 or later

### Why So Much Memory?

The MLX training loads **three separate Qwen2.5-3B models** simultaneously:

1. **PyTorch Model (LocalModelClient):** 6-8GB
   - Used for extracting embeddings from episodes
   - Runs on MPS in FP16

2. **MLX Policy Network:** 6-8GB
   - LoRA-adapted Qwen2.5-3B for action selection
   - 7.3M trainable LoRA parameters

3. **MLX Scorer Network:** 6-8GB
   - LoRA-adapted Qwen2.5-3B for quality scoring
   - 3.7M trainable LoRA parameters

**Total Model Memory:** ~18-24GB + ~10-15GB activations/gradients = **30-40GB peak**

## Project Setup

### 1. Clone Repository

```bash
git clone https://github.com/georgepok/self-learning-bootstrap.git
cd self-learning-bootstrap
```

### 2. Create Virtual Environment

```bash
python3.12 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key dependencies:**
- `mlx>=0.4.0` - Apple's MLX framework
- `mlx-lm>=0.5.0` - MLX language model utilities
- `torch>=2.0.0` - PyTorch for embedding extraction
- `transformers>=4.36.0` - Hugging Face transformers
- `numpy`, `tqdm`, `pyyaml`

### 4. Verify Data Files

Ensure these files exist:
```
data/synthetic/train_episodes.jsonl  (677 episodes)
data/synthetic/val_episodes.jsonl    (142 episodes)
config/config.yaml
```

## Running the Training

### Basic Command

```bash
source venv/bin/activate
python experiments/stage4_training_mlx.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 5 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --samples-per-state 4
```

### Command Options

| Option | Default | Description |
|--------|---------|-------------|
| `--epochs` | 5 | Number of training epochs |
| `--batch-size` | 4 | Episodes per batch (don't increase - memory!) |
| `--learning-rate` | 1e-4 | Adam learning rate |
| `--samples-per-state` | 4 | Actions sampled per state for GRPO |
| `--save-dir` | `models` | Directory to save checkpoints |
| `--max-batches` | None | Limit batches per epoch (for testing) |
| `--log-interval` | 1 | Log metrics every N batches |

### Running in Background with Logging

```bash
nohup python experiments/stage4_training_mlx.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 5 \
  --batch-size 4 \
  --learning-rate 1e-4 \
  --samples-per-state 4 \
  2>&1 | tee logs/stage4_mlx_training_$(date +%Y%m%d_%H%M%S).log &
```

### Monitor Progress

```bash
# Watch log file
tail -f logs/stage4_mlx_training_*.log

# Check memory usage
ps aux | grep stage4_training_mlx

# Check system memory
vm_stat | grep -E "Pages (free|active|wired)"
```

## Expected Performance

### Training Time

| Metric | Value |
|--------|-------|
| **Time per batch** | ~2 minutes |
| **Batches per epoch** | 170 (677 episodes ÷ 4) |
| **Time per epoch** | ~340 minutes (~5.7 hours) |
| **Total time (5 epochs)** | ~28 hours |

### Why So Slow?

Each batch performs **16 sequential forward passes** through the scorer:
- batch_size=4 × samples_per_state=4 = 16 scorer calls
- Each scorer call runs through all 28 Qwen2.5-3B transformer layers
- 16 × 7.5 seconds ≈ 120 seconds per batch

## Known Issues

### 1. Triple Model Loading
- **Problem:** Loads Qwen2.5-3B three separate times
- **Impact:** 18-24GB base memory usage
- **Potential fix:** Share embedding extraction between models
- **Status:** Not yet implemented

### 2. Inefficient Scoring Loop
- **Problem:** Scores actions one-by-one instead of batching
- **Impact:** 10-15x slower than necessary
- **Potential fix:** Use `scorer.score_batch()` instead of loop
- **Status:** Method exists but not used in training loop

### 3. Memory Leaks
- **Problem:** May accumulate memory over long runs
- **Impact:** Could crash after several hours
- **Workaround:** Monitor memory and restart if needed

## Output Files

### Model Checkpoints

```
models/stage4_mlx_policy_best.safetensors  - Best model (by validation reward)
models/stage4_mlx_scorer_best.safetensors  - Best scorer (if saved)
```

### Log Files

```
logs/stage4_mlx_training_*.log  - Training logs with metrics
```

### Expected Metrics

**During Training:**
- Loss: Should decrease from ~1.5 to ~0.0005
- Reward: Should increase from ~0.07 to ~0.6+
- Gradient Norm: Starts at ~60-160, should stabilize
- Policy Entropy: Should decrease (policy becoming more confident)

**Validation:**
- Avg Reward: Target >0.6
- Action distribution should be balanced across all 5 actions

## Alternative: PyTorch-Based Training

If MLX training is too slow or memory-constrained, use the PyTorch version instead:

```bash
python experiments/stage4_training_grpo_with_refinement.py \
  --config config/config.yaml \
  --train-data data/synthetic/train_episodes.jsonl \
  --val-data data/synthetic/val_episodes.jsonl \
  --epochs 5 \
  --batch-size 16 \
  --device mps
```

**Advantages:**
- Only loads 2 models (not 3)
- Much faster: ~6 seconds per epoch
- Completed successfully in previous runs
- **Recommended for most users**

## Troubleshooting

### Out of Memory Error

**Symptoms:**
```
MemoryError: Failed to allocate memory
```

**Solutions:**
1. Reduce `--batch-size` to 2 or 1
2. Reduce `--samples-per-state` to 2
3. Use PyTorch version instead
4. Get a machine with more unified memory

### Training Hangs

**Symptoms:** No log output for >5 minutes

**Solutions:**
1. Check `top` or Activity Monitor - is Python using CPU?
2. Check memory pressure - is system swapping?
3. Kill and restart with smaller batch size

### Models Not Loading

**Symptoms:**
```
OSError: Cannot find model files
```

**Solutions:**
1. Check internet connection (models download from HuggingFace)
2. Set cache directory: `export HF_HOME=/path/to/cache`
3. Pre-download models manually

## Pre-Training Checklist

Before starting training on the large machine:

- [ ] Machine has 64GB+ unified memory
- [ ] Git repository cloned and up to date
- [ ] Virtual environment created and activated
- [ ] All dependencies installed (`pip install -r requirements.txt`)
- [ ] Data files present (`data/synthetic/*.jsonl`)
- [ ] Enough disk space (20GB+)
- [ ] Network connection for model download
- [ ] Screen/tmux session or nohup for long run
- [ ] Monitoring plan (log tail, memory checks)

## Post-Training

After training completes:

1. **Verify checkpoint:** Check `models/stage4_mlx_policy_best.safetensors` exists
2. **Review logs:** Look for final validation reward >0.6
3. **Test model:** Run evaluation script (TBD)
4. **Save results:** Copy logs and checkpoints to permanent storage
5. **Push to GitHub:** Commit trained models (if <100MB) or save externally

## Contact

If you encounter issues not covered here, check the project documentation or logs for more details.

---

**Last Updated:** October 29, 2025
**Status:** MLX training tested but incomplete due to memory constraints on 32GB machine
**Recommendation:** Use PyTorch version (`stage4_training_grpo_with_refinement.py`) unless you specifically need MLX