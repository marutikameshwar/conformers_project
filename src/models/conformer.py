import torch
import torch.nn as nn
import torchaudio

class VoxScaleConformer(nn.Module):
    def __init__(self, 
                 input_dim=80, 
                 num_heads=8, 
                 ffn_dim=512, 
                 num_layers=16, 
                 depthwise_conv_kernel_size=31, 
                 dropout=0.1, 
                 use_flash_attention=True):
        super(VoxScaleConformer, self).__init__()
        
        # PyTorch 2.0+ handles Memory Efficient / Flash Attention automatically 
        # when scaled_dot_product_attention is used under the hood if it's feasible,
        # but torchaudio's Conformer is standard. We enable SDPA context manager
        # during training in the engine.
        self.use_flash_attention = use_flash_attention
        
        # We use torchaudio's Conformer architecture. 
        self.conformer = torchaudio.models.Conformer(
            input_dim=input_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            num_layers=num_layers,
            depthwise_conv_kernel_size=depthwise_conv_kernel_size,
            dropout=dropout
        )
        
        # Output projection to some dummy vocab size for ASR (e.g. characters or subwords)
        # Using 500 as an arbitrary vocab size placeholder for CTC/RNNT projection.
        self.vocab_size = 500 
        self.output_linear = nn.Linear(input_dim, self.vocab_size)

    def forward(self, x, lengths):
        """
        x: Tensor of shape (batch, time, freq)
        lengths: Tensor of shape (batch,)
        """
        if self.use_flash_attention and torch.cuda.is_available():
            # Enabling SDPA optimized backends. Backends are enabled by default in PyTorch 2.x
            # We explicitly enforce them to be FlashAttention/Math if available.
            with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=True, enable_mem_efficient=True):
                outputs, output_lengths = self.conformer(x, lengths)
        else:
            outputs, output_lengths = self.conformer(x, lengths)
            
        logits = self.output_linear(outputs)
        return logits, output_lengths
