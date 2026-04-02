import torch
import torch.nn as nn
import torch.nn.functional as F


class CodecLoss(nn.Module):
    def __init__(self, sample_rate=16000, eps=1e-8, stft_nffts=None, use_adversarial=False):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.perceptual_loss = nn.MSELoss()
        self.commit_loss = nn.MSELoss()
        self.sample_rate = sample_rate
        self.eps = eps
        self.use_adversarial = use_adversarial

        # STFT configurations
        if stft_nffts is None:
            self.stft_configs = [
                {"n_fft": 512, "hop_length": 128},
                {"n_fft": 1024, "hop_length": 256},
                {"n_fft": 2048, "hop_length": 512},
            ]
        else:
            self.stft_configs = stft_nffts

        # Loss weights - adjust based on whether adversarial loss is used
        if use_adversarial:
            self.weights = {
                "l1": 0.5,           # Reduced when using adversarial
                "stft": 2.0,         # Keep STFT important
                "perceptual": 0.3,   # Reduced
                "commit": 0.1,       # Keep low
                "gen_adv": 1.0,      # Generator adversarial loss
                "feat_match": 4.0,   # Feature matching (important!)
            }
        else:
            self.weights = {
                "l1": 1.0,
                "stft": 3.0,
                "perceptual": 0.5,
                "commit": 0.1,
                "gen_adv": 0.0,
                "feat_match": 0.0,
            }

    def _align_waveforms(self, x, recon):
        """Ensure x and recon have same time length. Expect shape (B, C, T)."""
        B, C, T_x = x.shape
        _, _, T_r = recon.shape
        if T_r > T_x:
            recon = recon[..., :T_x]
        elif T_r < T_x:
            recon = F.pad(recon, (0, T_x - T_r))
        return x, recon

    def _sanitize_tensor(self, t, replace_with=0.0):
        """Replace non-finite values with a finite number."""
        if not torch.isfinite(t).all():
            repl = torch.full_like(t, replace_with)
            t = torch.where(torch.isfinite(t), t, repl)
        return t

    def _mag_from_stft(self, waveform, n_fft, hop_length):
        """
        waveform: (B, T)
        returns magnitude (B, F, Tframe)
        """
        window = torch.hann_window(n_fft, device=waveform.device)
        stft_res = torch.stft(
            waveform,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=n_fft,
            window=window,
            center=True,
            return_complex=True,
        )
        mag = torch.abs(stft_res)
        mag = mag.clamp_min(self.eps)
        return mag

    def _spectral_convergence(self, mag_x, mag_recon):
        """Spectral convergence loss."""
        return torch.norm(mag_x - mag_recon, p="fro") / (torch.norm(mag_x, p="fro") + self.eps)

    def _log_stft_magnitude_loss(self, mag_x, mag_recon):
        """Log-magnitude L1 loss."""
        return F.l1_loss(torch.log(mag_x + self.eps), torch.log(mag_recon + self.eps))

    def forward(self, x, recon, latents, semantic_embeds, quantized, 
                disc_real_outputs=None, disc_fake_outputs=None, 
                fmap_real=None, fmap_fake=None):
        """
        Main loss computation
        
        Args:
            x: real waveform (B, 1, T)
            recon: reconstructed waveform (B, 1, T)
            latents: latent representations
            semantic_embeds: semantic embeddings
            quantized: quantized latents
            disc_real_outputs: discriminator outputs on real (optional)
            disc_fake_outputs: discriminator outputs on fake (optional)
            fmap_real: real feature maps (optional)
            fmap_fake: fake feature maps (optional)
        """
        device = x.device
        
        # Align time dimensions
        x, recon = self._align_waveforms(x, recon)

        # Clamp to valid range
        x = torch.clamp(x, -1.0, 1.0)
        recon = torch.clamp(recon, -1.0, 1.0)

        # Sanitize inputs
        x = self._sanitize_tensor(x, replace_with=0.0)
        recon = self._sanitize_tensor(recon, replace_with=0.0)

        # --- Time-domain L1 Loss ---
        l1 = self.l1_loss(x, recon)
        if not torch.isfinite(l1).all():
            l1 = torch.tensor(0.0, device=device)

        # --- Multi-resolution STFT Loss ---
        if x.ndim == 3 and x.shape[1] == 1:
            x_stft_in = x.squeeze(1)
            recon_stft_in = recon.squeeze(1)
        else:
            x_stft_in = x.mean(dim=1)
            recon_stft_in = recon.mean(dim=1)

        stft_loss = 0.0
        spec_conv_loss = 0.0
        log_mag_loss = 0.0
        
        for cfg in self.stft_configs:
            n_fft = cfg["n_fft"]
            hop = cfg["hop_length"]
            
            mag_x = self._mag_from_stft(x_stft_in, n_fft=n_fft, hop_length=hop)
            mag_recon = self._mag_from_stft(recon_stft_in, n_fft=n_fft, hop_length=hop)

            mag_x = self._sanitize_tensor(mag_x, replace_with=self.eps)
            mag_recon = self._sanitize_tensor(mag_recon, replace_with=self.eps)

            # Spectral convergence
            sc = self._spectral_convergence(mag_x, mag_recon)
            if torch.isfinite(sc).all():
                spec_conv_loss += sc
            
            # Log-magnitude L1
            lm = self._log_stft_magnitude_loss(mag_x, mag_recon)
            if torch.isfinite(lm).all():
                log_mag_loss += lm

        spec_conv_loss = spec_conv_loss / len(self.stft_configs)
        log_mag_loss = log_mag_loss / len(self.stft_configs)
        stft_loss = spec_conv_loss + log_mag_loss

        # --- Perceptual Loss (semantic alignment) ---
        if semantic_embeds is not None and latents is not None:
            semantic_embeds = self._sanitize_tensor(semantic_embeds, replace_with=0.0)
            latents = self._sanitize_tensor(latents, replace_with=0.0)
            min_len = min(latents.shape[1], semantic_embeds.shape[1])
            if min_len > 0:
                percep_loss = self.perceptual_loss(
                    latents[:, :min_len], semantic_embeds[:, :min_len]
                )
                if not torch.isfinite(percep_loss).all():
                    percep_loss = torch.tensor(0.0, device=device)
            else:
                percep_loss = torch.tensor(0.0, device=device)
        else:
            percep_loss = torch.tensor(0.0, device=device)

        # --- Commitment Loss (quantization) ---
        if latents is not None and quantized is not None:
            latents = self._sanitize_tensor(latents, replace_with=0.0)
            quantized = self._sanitize_tensor(quantized, replace_with=0.0)
            min_len = min(latents.shape[1], quantized.shape[1])
            if min_len > 0:
                commit_loss = self.commit_loss(
                    latents[:, :min_len].detach(), quantized[:, :min_len]
                )
                if not torch.isfinite(commit_loss).all():
                    commit_loss = torch.tensor(0.0, device=device)
            else:
                commit_loss = torch.tensor(0.0, device=device)
        else:
            commit_loss = torch.tensor(0.0, device=device)

        # --- Adversarial Losses (if enabled) ---
        gen_adv_loss = torch.tensor(0.0, device=device)
        feat_match_loss = torch.tensor(0.0, device=device)
        
        if self.use_adversarial and disc_fake_outputs is not None:
            # Generator adversarial loss
            for dg in disc_fake_outputs:
                gen_adv_loss += torch.mean(torch.clamp(1 - dg, min=0))
            
            # Feature matching loss
            if fmap_real is not None and fmap_fake is not None:
                for dr, dg in zip(fmap_real, fmap_fake):
                    for rl, gl in zip(dr, dg):
                        feat_match_loss += torch.mean(torch.abs(rl - gl))
                feat_match_loss = feat_match_loss * 2  # scale factor

        # --- Total Generator Loss ---
        total_loss = (
            self.weights["l1"] * l1 +
            self.weights["stft"] * stft_loss +
            self.weights["perceptual"] * percep_loss +
            self.weights["commit"] * commit_loss +
            self.weights["gen_adv"] * gen_adv_loss +
            self.weights["feat_match"] * feat_match_loss
        )

        if not torch.isfinite(total_loss).all():
            print("⚠️ Non-finite total_loss detected")
            total_loss = torch.tensor(0.0, device=device)

        return {
            "total_loss": total_loss,
            "l1_loss": l1,
            "stft_loss": stft_loss,
            "spectral_convergence": spec_conv_loss,
            "log_magnitude_loss": log_mag_loss,
            "perceptual_loss": percep_loss,
            "commit_loss": commit_loss,
            "gen_adv_loss": gen_adv_loss,
            "feat_match_loss": feat_match_loss,
        }


def discriminator_loss(disc_real_outputs, disc_generated_outputs):
    """
    Discriminator loss (hinge loss)
    """
    loss = 0
    r_losses = []
    g_losses = []
    
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean(torch.clamp(1 - dr, min=0))
        g_loss = torch.mean(torch.clamp(1 + dg, min=0))
        r_losses.append(r_loss)
        g_losses.append(g_loss)
        loss += (r_loss + g_loss)
    
    return loss, r_losses, g_losses