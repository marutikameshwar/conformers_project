# VoxScale: Distributed Conformer ASR Training Pipeline

VoxScale is a production-grade Automatic Speech Recognition (ASR) training pipeline built with PyTorch and torchaudio. It implements a memory-efficient Conformer-Transformer encoder with FlashAttention, robust data augmentation (noise + reverberation), and multi-GPU distributed training using `DistributedDataParallel` (DDP).

## Features
- **Model**: `torchaudio.models.Conformer` with native PyTorch 2.x SDPA (Scaled Dot-Product Attention) backends for FlashAttention.
- **Distributed Engine**: Multi-node/multi-GPU training using PyTorch DDP.
- **Optimization**: Automatic Mixed Precision (AMP/FP16) scaling for increased throughput.
- **Robustness Layer**: Real-time injection of white noise (controlled SNR) and Room Impulse Response (RIR) reverberation using `torchaudio.sox_effects`.

## Project Structure
- `src/models`: Conformer architecture definitions.
- `src/data_loader`: Custom `torchaudio.Dataset` with data augmentations.
- `src/distributed`: DDP initialization and mixed-precision engine logic.
- `configs`: YAML configurations for scaling up/down hyperparams.

## How to Run (Local Docker Cluster)

To seamlessly test the distributed setup on a single machine, we provide a simulated 2-Node cluster using Docker Compose:

1. Build and Start the Cluster:
```bash
docker-compose up --build
```
This spawns `node0` (Rank 0) and `node1` (Rank 1). The two containers communicate over the bridged network `voxscale_net` using the PyTorch DDP `gloo` backend (or `nccl` if GPUs are passed through).

## Word Error Rate (WER) Evaluation

The evaluation of the acoustic model is based on **Word Error Rate (WER)**. WER is a common metric in speech recognition that represents the proportion of word errors relative to the total number of words in the reference text:

$$ \text{WER} = \frac{S + D + I}{N} $$
- **S** = Substitutions (words incorrectly transcribed)
- **D** = Deletions (words omitted from transcript)
- **I** = Insertions (extra words added)
- **N** = Total words in reference

During the training pipeline (in `src/distributed/engine.py`), we implement a real-time tracking metric that decodes the batch CTC alignments greedily and computes WER using the `jiwer` library.

## Multi-GPU Optimization Strategies

For massive-scale ASR training, maximizing GPU utilization is mandatory:
1. **FlashAttention**: We force PyTorch kernel selection to Memory-Efficient/Flash Attention implementations. This drastically reduces the $O(L^2)$ memory footprint characteristics of long audio sequences.
2. **DistributedDataParallel (DDP)**: Reduces model training time almost linearly across multiple devices. The DDP engine synchronizes gradients across all nodes securely.
3. **Mixed Precision (FP16)**: Using `torch.cuda.amp.autocast()`, the model processes forward passes and loss scaling in Half-Precision where possible, speeding up Tensor Cores computation while avoiding gradient underflow.
