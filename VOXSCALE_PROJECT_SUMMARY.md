# VoxScale: Distributed Conformer ASR Training Pipeline

## Project Overview
VoxScale is a production-grade Automatic Speech Recognition (ASR) distributed training pipeline. It is built using **PyTorch** and **torchaudio**, focusing on scalability, memory efficiency, and robustness in varied acoustic environments. The system simulates a multi-node cluster environment and implements advanced optimization techniques for processing large-scale audio datasets.

## Architecture & Core Components

The project is structured into modular components for maintainability and scalability:

### 1. Acoustic Model (`src/models/conformer.py`)
- **Architecture**: Conformer-Transformer encoder.
- **Key Technology**: Integrates PyTorch 2.x native Scaled Dot-Product Attention (SDPA), which automatically leverages **FlashAttention** when available. This drastically reduces the $O(L^2)$ memory footprint associated with long sequence audio processing.
- **Hyperparameters**: 80-dimensional feature input, 16 layers, 8 attention heads, 512 FFN dimension, and a depthwise convolution kernel size of 31.

### 2. Robust Data Pipeline (`src/data_loader/dataset.py`)
- **Base**: Custom PyTorch `Dataset` tailored for audio features (Mel-Spectrograms).
- **Robustness Layer**: Real-time data augmentation to handle varied acoustic environments.
  - **Noise Injection**: Injects white noise at a randomly uniform Signal-to-Noise Ratio (SNR) between 5dB and 20dB.
  - **Simulated Reverberation**: Applies Room Impulse Responses (RIRs) using `torchaudio.sox_effects` to simulate real-world echo and acoustic damping.

### 3. Distributed Training Engine (`src/distributed/engine.py`)
- **Multi-GPU/Multi-Node Scaling**: Utilizes PyTorch `DistributedDataParallel` (DDP) to parallelize model training across multiple devices/nodes, synchronizing gradients efficiently.
- **Mixed Precision**: Employs Automatic Mixed Precision (AMP / FP16) via `torch.cuda.amp` to accelerate Tensor Core operations and reduce VRAM usage without underflowing gradients.
- **Metrics Evaluation**: Implements real-time Word Error Rate (WER) computation using the `jiwer` library during the training loop.
- **Loss Function**: Connectionist Temporal Classification (CTC) Loss.

### 4. Configuration (`configs/train_config.yaml`)
- Centralized YAML configuration controlling model sizing, training hyperparameters (batch size, learning rate with warmup), data augmentation probabilities, and distributed backend selection.

## Infrastructure & Deployment

The pipeline is containerized to ensure reproducibility and out-of-the-box cluster simulation:

- **Environment**: Containerized via `Dockerfile` using the `pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime` base image, enriched with audio-specific system dependencies (`sox`).
- **Cluster Simulation**: A `docker-compose.yml` file is provided to simulate a 2-Node cluster locally for DDP testing without requiring a physical HPC cluster. It uses the `gloo` backend for cross-container CPU clustering (or `nccl` for Linux/GPUs).

## Evaluation Metric: Word Error Rate (WER)

The primary metric for validating the model's transcription accuracy is WER:
$$ \text{WER} = \frac{S + D + I}{N} $$
Where:
- **S** = Substitutions
- **D** = Deletions
- **I** = Insertions
- **N** = Total Words

## Getting Started

To execute a simulated distributed training run locally:
1. Ensure Docker and Docker Compose are installed and the Docker daemon is running.
2. Run the cluster:
   ```bash
   docker-compose up --build
   ```
This will initialize Node 0 and Node 1, establish the DDP process group, and begin the mixed-precision training loop.
