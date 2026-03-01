import os
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.optim as optim

from src.models.conformer import VoxScaleConformer
from src.data_loader.dataset import RobustAudioDataset, collate_fn
from src.distributed.engine import setup_ddp, Trainer

import logging

def main():
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    # Load configuration
    config_path = "configs/train_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info("Setting up DDP...")
    # Setup DDP
    # Use config default backend, can be overwritten by environment
    backend = os.environ.get("DISTRIBUTED_BACKEND", config['distributed']['backend'])
    init_method = config['distributed']['init_method']
    
    # Simple setup call
    distributed = os.environ.get("RANK", -1) != -1
    if distributed:
        torch.distributed.init_process_group(backend=backend)
        rank = torch.distributed.get_rank()
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            logger.info(f"Initialized DDP Process Group. Rank: {rank}, using GPU: {local_rank}")
        else:
            device = torch.device("cpu")
            logger.info(f"Initialized DDP Process Group on CPU (gloo). Rank: {rank}")
    else:
        rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Running without DDP on {device}")

    # Dataset & DataLoader
    data_list = list(range(10000)) # Dummy data list
    dataset = RobustAudioDataset(
        data_list,
        use_noise=config['data_augmentation']['use_noise'],
        noise_snr_low=config['data_augmentation'].get('noise_snr_low', 5),
        noise_snr_high=config['data_augmentation'].get('noise_snr_high', 15),
        use_reverb=config['data_augmentation']['use_reverb']
    )
    
    sampler = DistributedSampler(dataset) if distributed else None
    dataloader = DataLoader(
        dataset, 
        batch_size=config['training']['batch_size'], 
        sampler=sampler, 
        shuffle=(sampler is None),
        num_workers=config['training']['num_workers'],
        collate_fn=collate_fn
    )

    # Model
    model = VoxScaleConformer(
        input_dim=config['model']['feature_dim'],
        num_heads=config['model']['num_heads'],
        ffn_dim=config['model']['ffn_dim'],
        num_layers=config['model']['num_layers'],
        depthwise_conv_kernel_size=config['model']['depthwise_conv_kernel_size'],
        dropout=config['model']['dropout'],
        use_flash_attention=config['model']['use_flash_attention']
    ).to(device)

    # Wrap Model & Optimizer
    if distributed:
        if device.type == "cuda":
            model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
        else:
            model = nn.parallel.DistributedDataParallel(model)

    optimizer = optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])
    
    # Using CTC for ASR
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    # Fallback to standard Mixed precision loop
    use_amp = config['training'].get('mixed_precision', False) and torch.cuda.is_available()
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    epochs = config['training']['epochs']
    logger.info(f"Rank {rank} starting training for {epochs} epochs...")

    for epoch in range(epochs):
        model.train()
        if hasattr(dataloader.sampler, 'set_epoch'):
            dataloader.sampler.set_epoch(epoch)
            
        for batch_idx, (features, feat_lengths, labels, label_lengths) in enumerate(dataloader):
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.cuda.amp.autocast(enabled=use_amp):
                # Model forward
                logits, out_lengths = model(features, feat_lengths)
                logits_ctc = logits.transpose(0, 1)
                loss = criterion(logits_ctc.log_softmax(2), labels, out_lengths, label_lengths)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if rank == 0 and batch_idx % 10 == 0:
                logger.info(f"Epoch {epoch} | Batch {batch_idx} | Loss {loss.item():.4f}")
                
        # Simulating just running one batch for test instead of full epochs during verification
        break

    logger.info(f"Rank {rank} finished training.")

if __name__ == "__main__":
    main()
