"""
D3PM: Discrete Denoising Diffusion Probabilistic Models

This implements the D3PM paradigm for discrete tokens (amino acids, SMILES, etc.)
The key idea: instead of adding Gaussian noise like in image diffusion, we use
a discrete corruption process (masking/uniform noise) for discrete tokens.

Reference: "Structured Denoising Diffusion Models in Discrete State-Spaces" (Austin et al., 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class D3PM:
    """
    Discrete Denoising Diffusion Probabilistic Model

    Forward process: q(x_t | x_0) - gradually corrupt clean tokens
    Reverse process: p(x_{t-1} | x_t) - denoise to recover original
    """

    def __init__(self, num_timesteps=1000, vocab_size=32, noise_schedule='cosine'):
        """
        Args:
            num_timesteps: Number of diffusion steps (T)
            vocab_size: Size of token vocabulary (includes special tokens like MASK)
            noise_schedule: Type of noise schedule ('linear' or 'cosine')
        """
        self.num_timesteps = num_timesteps
        self.vocab_size = vocab_size

        # Special token for masking (we'll use the last token in vocab)
        self.mask_token_id = vocab_size - 1

        # Create noise schedule: probability of keeping original token at each timestep
        if noise_schedule == 'linear':
            # Linear schedule: beta_t linearly increases from 0 to 1
            self.beta = np.linspace(0.0001, 0.02, num_timesteps)
        elif noise_schedule == 'cosine':
            # Cosine schedule (better for discrete data)
            steps = np.arange(num_timesteps + 1, dtype=np.float64) / num_timesteps
            alpha_bar = np.cos((steps + 0.008) / 1.008 * np.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            self.beta = 1 - alpha_bar[1:] / alpha_bar[:-1]
            self.beta = np.clip(self.beta, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown noise schedule: {noise_schedule}")

        # Alpha: probability of keeping original token
        self.alpha = 1 - self.beta

        # Alpha_bar: cumulative product (probability of keeping original token from x_0 to x_t)
        self.alpha_bar = np.cumprod(self.alpha)

        # Convert to tensors for efficient computation
        self.register_buffer('alpha_t', torch.from_numpy(self.alpha).float())
        self.register_buffer('alpha_bar_t', torch.from_numpy(self.alpha_bar).float())
        self.register_buffer('beta_t', torch.from_numpy(self.beta).float())

    def register_buffer(self, name, tensor):
        """Helper to store tensors (mimics nn.Module.register_buffer)"""
        if not hasattr(self, '_buffers'):
            self._buffers = {}
        self._buffers[name] = tensor

    def get_buffer(self, name):
        """Get a registered buffer"""
        return self._buffers.get(name)

    def q_sample(self, x_0, t, noise=None):
        """
        Forward diffusion: sample from q(x_t | x_0)

        At each timestep t, we keep the original token with probability alpha_bar_t,
        otherwise replace with uniform noise or mask token.

        Args:
            x_0: Clean tokens, shape (batch_size, seq_len)
            t: Timestep, shape (batch_size,)
            noise: Optional pre-sampled noise

        Returns:
            x_t: Noised tokens at timestep t
        """
        batch_size, seq_len = x_0.shape
        device = x_0.device

        # Get alpha_bar for each sample's timestep
        alpha_bar = self.get_buffer('alpha_bar_t')[t].to(device)  # (batch_size,)
        alpha_bar = alpha_bar.view(-1, 1)  # (batch_size, 1)

        # Decide which tokens to keep vs corrupt
        keep_mask = torch.rand(batch_size, seq_len, device=device) < alpha_bar

        # For corrupted tokens, replace with mask token
        # (Could also use uniform noise over vocabulary, but masking is simpler)
        if noise is None:
            noise = torch.randint(0, self.vocab_size - 1, (batch_size, seq_len), device=device)

        # Apply corruption
        x_t = torch.where(keep_mask, x_0, self.mask_token_id * torch.ones_like(x_0))

        return x_t

    def p_sample(self, model, x_t, t, temperature=1.0):
        """
        Reverse diffusion: sample from p(x_{t-1} | x_t)

        Use the model to predict x_0, then sample x_{t-1} from q(x_{t-1} | x_t, x_0)

        Args:
            model: Denoising model that predicts logits for x_0
            x_t: Noised tokens at timestep t, shape (batch_size, seq_len)
            t: Timestep, shape (batch_size,)
            temperature: Sampling temperature

        Returns:
            x_{t-1}: Denoised tokens at timestep t-1
        """
        batch_size, seq_len = x_t.shape
        device = x_t.device

        # Model predicts logits for the clean tokens x_0
        logits = model(x_t, t)  # (batch_size, seq_len, vocab_size)

        # Sample x_0 from predicted distribution
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        x_0_pred = torch.multinomial(
            probs.view(-1, self.vocab_size),
            num_samples=1
        ).view(batch_size, seq_len)

        # If t == 0, we're done
        if t[0] == 0:
            return x_0_pred

        # Otherwise, sample x_{t-1} from q(x_{t-1} | x_t, x_0)
        # This is the "posterior" step in diffusion
        alpha_bar_t = self.get_buffer('alpha_bar_t')[t].to(device).view(-1, 1)
        alpha_bar_t_prev = self.get_buffer('alpha_bar_t')[t - 1].to(device).view(-1, 1)

        # Probability of keeping predicted x_0
        keep_prob = (alpha_bar_t_prev / alpha_bar_t).clamp(0, 1)
        keep_mask = torch.rand(batch_size, seq_len, device=device) < keep_prob

        # Mix x_0_pred with noise
        x_t_minus_1 = torch.where(
            keep_mask,
            x_0_pred,
            self.mask_token_id * torch.ones_like(x_0_pred)
        )

        return x_t_minus_1

    def sample(self, model, shape, device='cpu', temperature=1.0, return_trajectory=False):
        """
        Generate samples by running the reverse diffusion process from pure noise.

        Args:
            model: Denoising model
            shape: (batch_size, seq_len)
            device: Device to generate on
            temperature: Sampling temperature
            return_trajectory: If True, return all intermediate steps

        Returns:
            Generated samples (and trajectory if requested)
        """
        batch_size, seq_len = shape

        # Start from pure noise (all mask tokens)
        x_t = self.mask_token_id * torch.ones(batch_size, seq_len, dtype=torch.long, device=device)

        trajectory = [x_t.cpu()] if return_trajectory else None

        # Iteratively denoise
        for t_idx in reversed(range(self.num_timesteps)):
            t = torch.full((batch_size,), t_idx, dtype=torch.long, device=device)
            x_t = self.p_sample(model, x_t, t, temperature=temperature)

            if return_trajectory:
                trajectory.append(x_t.cpu())

        if return_trajectory:
            return x_t, trajectory
        return x_t

    def compute_loss(self, model, x_0):
        """
        Compute the denoising loss.

        The model learns to predict the original tokens x_0 given noised tokens x_t and timestep t.

        Args:
            model: Denoising model
            x_0: Clean tokens, shape (batch_size, seq_len)

        Returns:
            loss: Cross-entropy loss
        """
        batch_size, seq_len = x_0.shape
        device = x_0.device

        # Sample random timesteps
        t = torch.randint(0, self.num_timesteps, (batch_size,), device=device)

        # Add noise
        x_t = self.q_sample(x_0, t)

        # Predict original tokens
        logits = model(x_t, t)  # (batch_size, seq_len, vocab_size)

        # Compute cross-entropy loss
        loss = F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            x_0.reshape(-1),
            reduction='mean'
        )

        return loss
