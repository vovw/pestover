"""
Minimal Transformer for Diffusion Language Model

Similar to nanoGPT, but adapted for diffusion:
- Takes noised tokens AND timestep as input
- Predicts logits for original clean tokens
- Uses causal or bidirectional attention (bidirectional for proteins/molecules)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention with optional causal masking"""

    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=False):
        super().__init__()
        assert n_embd % n_head == 0

        self.n_head = n_head
        self.n_embd = n_embd
        self.causal = causal

        # Q, K, V projections
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # Output projection
        self.c_proj = nn.Linear(n_embd, n_embd)

        # Regularization
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal mask (if needed)
        if causal:
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
            )

    def forward(self, x):
        B, T, C = x.size()  # batch, sequence length, embedding dim

        # Calculate Q, K, V
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Attention
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

        if self.causal:
            att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = att @ v  # (B, nh, T, hs)

        # Reassemble heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    """Position-wise feed-forward network"""

    def __init__(self, n_embd, dropout=0.1):
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """Transformer block: attention + MLP with residual connections"""

    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout, causal)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal embeddings for timestep (from Attention Is All You Need)"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        """
        Args:
            t: timestep tensor of shape (batch_size,)
        Returns:
            embeddings: tensor of shape (batch_size, dim)
        """
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class DiffusionTransformer(nn.Module):
    """
    Transformer that takes noised tokens + timestep and predicts clean tokens.

    This is the "denoising model" used in the diffusion process.
    """

    def __init__(
        self,
        vocab_size=32,
        block_size=128,
        n_layer=6,
        n_head=8,
        n_embd=256,
        dropout=0.1,
        causal=False,  # False for proteins/molecules (bidirectional better)
    ):
        super().__init__()
        self.block_size = block_size
        self.vocab_size = vocab_size

        # Token embeddings
        self.tok_emb = nn.Embedding(vocab_size, n_embd)

        # Positional embeddings (learned)
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, n_embd))

        # Timestep embedding (sinusoidal + MLP)
        self.time_emb = nn.Sequential(
            SinusoidalPositionEmbedding(n_embd),
            nn.Linear(n_embd, n_embd * 4),
            nn.GELU(),
            nn.Linear(n_embd * 4, n_embd),
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, block_size, dropout, causal)
            for _ in range(n_layer)
        ])

        # Final layer norm
        self.ln_f = nn.LayerNorm(n_embd)

        # Output head: predict logits over vocabulary
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)
        print(f"Model parameters: {sum(p.numel() for p in self.parameters()) / 1e6:.2f}M")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def forward(self, x, t):
        """
        Args:
            x: Noised token indices, shape (batch_size, seq_len)
            t: Timestep, shape (batch_size,)

        Returns:
            logits: Predicted logits for clean tokens, shape (batch_size, seq_len, vocab_size)
        """
        B, T = x.shape
        assert T <= self.block_size, f"Sequence length {T} exceeds block size {self.block_size}"

        # Token embeddings
        tok_emb = self.tok_emb(x)  # (B, T, n_embd)

        # Positional embeddings
        pos_emb = self.pos_emb[:, :T, :]  # (1, T, n_embd)

        # Timestep embeddings (broadcast to all positions)
        time_emb = self.time_emb(t)  # (B, n_embd)
        time_emb = time_emb[:, None, :]  # (B, 1, n_embd)

        # Combine all embeddings
        x = tok_emb + pos_emb + time_emb  # (B, T, n_embd)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm
        x = self.ln_f(x)

        # Project to vocabulary logits
        logits = self.head(x)  # (B, T, vocab_size)

        return logits

    def get_num_params(self):
        """Return the number of parameters in the model"""
        return sum(p.numel() for p in self.parameters())
