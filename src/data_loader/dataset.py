import torch
import torchaudio
from torch.utils.data import Dataset
import random

class RobustAudioDataset(Dataset):
    def __init__(self, data_list, use_noise=True, noise_snr_low=5, noise_snr_high=20, use_reverb=True):
        """
        Dummy dataset for simulating VoxScale training with robust augmentations.
        data_list: Dummy parameter, e.g., a list of integers to represent size.
        """
        self.data_list = data_list
        self.use_noise = use_noise
        self.noise_snr_low = noise_snr_low
        self.noise_snr_high = noise_snr_high
        self.use_reverb = use_reverb
        
        # We simulate MelSpectrogram features of 80 dims.
        self.feature_dim = 80

    def __len__(self):
        return len(self.data_list)

    def _add_noise(self, waveform):
        # Dummy augmentation: Add White Noise at random SNR
        noise = torch.randn_like(waveform)
        snr = random.uniform(self.noise_snr_low, self.noise_snr_high)
        # Power of signal / Power of noise
        sig_power = waveform.norm(p=2) ** 2
        noise_power = noise.norm(p=2) ** 2
        if noise_power > 0:
            scale = torch.sqrt(sig_power / (noise_power * (10 ** (snr / 10))))
            return waveform + scale * noise
        return waveform

    def _add_reverb(self, waveform):
        # Using torchaudio's transient effects for simulated Room Impulse Response
        # We use a simple synthetic reverb
        if not hasattr(torchaudio, 'sox_effects'):
            return waveform # Fallback on Windows without Sox
            
        effects = [
            ["reverb", "50", "50", "100", "100", "0", "0"],
            ["channels", "1"]
        ]
        # sox_effects requires (channels, time) shape
        waveform, _ = torchaudio.sox_effects.apply_effects_tensor(waveform, 16000, effects)
        return waveform

    def __getitem__(self, idx):
        # Generate random audio waveform: 1 second at 16kHz
        waveform = torch.randn(1, 16000)
        
        if self.use_reverb and random.random() > 0.5:
            waveform = self._add_reverb(waveform)
            
        if self.use_noise and random.random() > 0.5:
            waveform = self._add_noise(waveform)
            
        # Extract features (simulate Mel-Spectrogram)
        # Sequence length varies slightly for padding demo. Let's make it 100 frames.
        time_steps = random.randint(80, 120)
        features = torch.randn(time_steps, self.feature_dim)
        
        # Label dummy tensor
        label_length = random.randint(10, 20)
        labels = torch.randint(1, 500, (label_length,))
        
        return features, labels

def collate_fn(batch):
    # Sort batch by feature length descending for packed sequence if needed
    batch = sorted(batch, key=lambda x: x[0].shape[0], reverse=True)
    
    features = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    feat_lengths = torch.tensor([f.shape[0] for f in features], dtype=torch.long)
    label_lengths = torch.tensor([l.shape[0] for l in labels], dtype=torch.long)
    
    # Pad features
    padded_features = torch.nn.utils.rnn.pad_sequence(features, batch_first=True)
    # Pad labels
    padded_labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True)
    
    return padded_features, feat_lengths, padded_labels, label_lengths
