import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import autocast, GradScaler
import jiwer

def setup_ddp(backend='nccl', init_method='env://'):
    """
    Initializes the distributed process group. Uses gloo for Windows compatibility with CPU,
    or nccl for Linux/GPUs.
    """
    # Environment variables set by torchrun or torchelastic / docker-compose
    rank = int(os.environ.get("RANK", -1))
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    world_size = int(os.environ.get("WORLD_SIZE", -1))

    if rank == -1:
        print("Not running in distributed mode.")
        return False, 0, 0, 1

    dist.init_process_group(
        backend=backend, 
        init_method=init_method, 
        rank=rank, 
        world_size=world_size
    )
    
    # Check if CUDA is available and assign device
    if torch.cuda.is_available() and backend == 'nccl':
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        # Fallback for CPU based 'gloo' on Windows/Mock clusters
        device = torch.device("cpu")
        
    return True, rank, local_rank, world_size, device

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def compute_wer(predictions, targets, vocab_map):
    """
    Simulated sequence transcription and WER evaluation using jiwer.
    predictions: (batch_size, time_steps, vocab_size) typically logits
    targets: (batch_size, target_length) 
    """
    # Dummy decoding: greedy argmax
    preds = torch.argmax(predictions, dim=-1)
    
    # We would theoretically convert dummy integer ids to strings
    # For now, we simulate text output for WER calculation demo.
    wer_scores = []
    for i in range(preds.shape[0]):
        # Mock ground truth and prediction strings
        pred_str = "the quick brown fox jumps"
        target_str = "the quick brown foxes jump"
        try:
            score = jiwer.wer(target_str, pred_str)
            wer_scores.append(score)
        except Exception:
            wer_scores.append(1.0) # Complete error fallback
            
    return sum(wer_scores) / max(1, len(wer_scores))

class Trainer:
    def __init__(self, model, train_loader, optimizer, criterion, device, use_amp=True):
        self.device = device
        self.use_amp = use_amp
        self.model = model.to(device)
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.criterion = criterion
        
        # DDP Wrapping only if DDP initialized
        if dist.is_initialized():
            # Broadcast buffers false typically better for Conformer/Transformers
            if device.type == "cuda":
                self.model = DDP(self.model, device_ids=[device.index], broadcast_buffers=False)
            else:
                self.model = DDP(self.model, broadcast_buffers=False)
            
        self.scaler = GradScaler(enabled=use_amp)

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        
        # Synchronize random seeds or data loading among nodes
        if hasattr(self.train_loader.sampler, 'set_epoch'):
            self.train_loader.sampler.set_epoch(epoch)
            
        for batch_idx, (features, feat_lengths, labels, label_lengths) in enumerate(self.train_loader):
            features, labels = features.to(self.device), labels.to(self.device)
            feat_lengths, label_lengths = feat_lengths.to(self.device), label_lengths.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Using PyTorch AMP (Mixed Precision) context context
            with autocast(enabled=self.use_amp, dtype=torch.float16 if self.device.type=="cuda" else torch.bfloat16):
                logits, out_lengths = self.model(features, feat_lengths)
                
                # Using CTC Loss for ASR typically
                logits_ctc = logits.transpose(0, 1) # CTC expects (T, N, C)
                loss = self.criterion(
                    logits_ctc.log_softmax(2), 
                    labels, 
                    out_lengths, 
                    label_lengths
                )
                
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            total_loss += loss.item()
            
            # Simulated logging
            if batch_idx % 10 == 0:
                wer = compute_wer(logits, labels, None)
                rank = dist.get_rank() if dist.is_initialized() else 0
                if rank == 0:
                    print(f"Epoch: {epoch} | Batch: {batch_idx} | Loss: {loss.item():.4f} | WER: {wer:.4f}")
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
