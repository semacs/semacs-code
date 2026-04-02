import torch
from torch.utils.data import Dataset
from utils.audio_processing import load_audio, augment_audio
from transformers import AutoFeatureExtractor
import random
import torch.nn.functional as F
from transformers import WhisperFeatureExtractor


class CustomAudioDataset(Dataset):
    def __init__(self, file_paths, sample_rate=16000, max_duration=30.0, training=False):
        """
        Dataset loader for a list of .wav file paths, using random audio segments for codec training.
        
        Args:
            file_paths (list): List of paths to .wav files.
            sample_rate (int): Target sample rate (default: 16000).
            max_duration (float): Maximum audio duration in seconds (default: 30.0).
            training (bool): Whether to apply data augmentation (default: False).
        """
        self.file_paths = file_paths
        self.sample_rate = sample_rate
        self.training = training
        self.min_audio_length = 96000  # Fixed segment length (6 seconds at 16kHz)
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained("zai-org/glm-4-voice-tokenizer")
    
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        """Load and preprocess audio, return random segment of length min_audio_length."""
        wav = load_audio(self.file_paths[idx], self.sample_rate)
        
        # Get the length of the loaded waveform
        length = wav.shape[-1]
        wav = wav[0,:]
        
        # If audio is shorter than min_audio_length, pad it
        if length < self.min_audio_length:
            wav = F.pad(wav, (0, self.min_audio_length - length))
            length = wav.shape[0]
        i = random.randint(0, length-self.min_audio_length)
        wav = wav[i:i+self.min_audio_length]

        wav_pad = F.pad(wav, (640, 640))

        inputs = self.feature_extractor(
            raw_speech=wav_pad,
            sampling_rate=16000,
            return_tensors="pt",
            # padding=True,
            return_attention_mask=True,
            padding="longest", pad_to_multiple_of=1280
        )
        out = {
 
            'wav': wav,
            'feat': inputs,
        }
        
        return out