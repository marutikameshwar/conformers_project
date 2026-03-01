import torch
import torchaudio
import yaml
from src.models.conformer import VoxScaleConformer

def extract_model_info():
    config_path = "configs/train_config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialize model
    model = VoxScaleConformer(
        input_dim=config['model']['feature_dim'],
        num_heads=config['model']['num_heads'],
        ffn_dim=config['model']['ffn_dim'],
        num_layers=config['model']['num_layers'],
        depthwise_conv_kernel_size=config['model']['depthwise_conv_kernel_size'],
        dropout=config['model']['dropout'],
        use_flash_attention=config['model']['use_flash_attention']
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    with open("model_parameters_info.txt", "w") as out:
        out.write("=========================================\n")
        out.write(" VoxScale Conformer Model Parameter Info \n")
        out.write("=========================================\n\n")
        
        out.write(f"Total Parameters: {total_params:,}\n")
        out.write(f"Trainable Parameters: {trainable_params:,}\n\n")
        
        out.write("Architecture Details:\n")
        out.write(f"- Input Feature Dimension: {config['model']['feature_dim']}\n")
        out.write(f"- Conformer Layers: {config['model']['num_layers']}\n")
        out.write(f"- Attention Heads: {config['model']['num_heads']}\n")
        out.write(f"- Feed Forward Dimension: {config['model']['ffn_dim']}\n")
        out.write(f"- Depthwise Conv Kernel: {config['model']['depthwise_conv_kernel_size']}\n")
        out.write(f"- Output Vocabulary Size: {model.vocab_size}\n\n")
        
        out.write("Parameter Breakdown by Layer:\n")
        out.write("-----------------------------\n")
        for name, param in model.named_parameters():
            if param.requires_grad:
                out.write(f"{name}: {param.numel():,} parameters | Shape: {list(param.shape)}\n")

if __name__ == "__main__":
    extract_model_info()
    print("Model parameters successfully extracted to model_parameters_info.txt")
