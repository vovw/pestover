"""
Training script for Diffusion Language Model

Trains a transformer to denoise protein/molecule sequences.
"""

import os
import math
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from model import DiffusionTransformer
from diffusion import D3PM


# ============================================================================
# Tokenizer for proteins and molecules
# ============================================================================

class SimpleTokenizer:
    """
    Simple character-level tokenizer for proteins (FASTA) and molecules (SMILES).
    """

    def __init__(self, vocab=None):
        if vocab is None:
            # Default vocabulary: common amino acids + SMILES characters
            # Amino acids: standard 20 + some extras
            amino_acids = "ACDEFGHIKLMNPQRSTVWY"
            # Common SMILES characters
            smiles_chars = "CNOPSFBrClI[]()=#@+\\-123456789"
            vocab = list(set(amino_acids + smiles_chars))

        # Add special tokens
        self.pad_token = "<PAD>"
        self.mask_token = "<MASK>"
        self.unk_token = "<UNK>"

        # Build vocabulary
        special_tokens = [self.pad_token, self.unk_token, self.mask_token]
        self.vocab = special_tokens + sorted(vocab)
        self.char2idx = {ch: idx for idx, ch in enumerate(self.vocab)}
        self.idx2char = {idx: ch for ch, idx in self.char2idx.items()}

        self.vocab_size = len(self.vocab)
        self.mask_token_id = self.char2idx[self.mask_token]
        self.pad_token_id = self.char2idx[self.pad_token]
        self.unk_token_id = self.char2idx[self.unk_token]

    def encode(self, text):
        """Convert string to list of token ids"""
        return [self.char2idx.get(ch, self.unk_token_id) for ch in text]

    def decode(self, ids):
        """Convert list of token ids to string"""
        return ''.join([self.idx2char.get(idx, self.unk_token) for idx in ids])

    def batch_encode(self, texts, max_length=128):
        """Encode a batch of texts with padding"""
        encoded = [self.encode(text)[:max_length] for text in texts]
        # Pad to max length
        for i in range(len(encoded)):
            encoded[i] = encoded[i] + [self.pad_token_id] * (max_length - len(encoded[i]))
        return torch.tensor(encoded, dtype=torch.long)


# ============================================================================
# Dataset
# ============================================================================

class ProteinDataset(Dataset):
    """Simple dataset for protein sequences or SMILES strings"""

    def __init__(self, sequences, tokenizer, max_length=128):
        """
        Args:
            sequences: List of protein sequences or SMILES strings
            tokenizer: SimpleTokenizer instance
            max_length: Maximum sequence length
        """
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        # Encode and pad
        tokens = self.tokenizer.encode(seq)[:self.max_length]
        # Pad to max_length
        tokens = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)


def create_toy_dataset(num_samples=1000, seq_type='protein'):
    """
    Create a toy dataset of random protein sequences or SMILES strings.

    For a real application, you'd load actual FASTA files or SMILES from databases.
    """
    import random

    if seq_type == 'protein':
        amino_acids = "ACDEFGHIKLMNPQRSTVWY"
        sequences = []
        for _ in range(num_samples):
            length = random.randint(20, 100)
            seq = ''.join(random.choices(amino_acids, k=length))
            sequences.append(seq)
    elif seq_type == 'smiles':
        # Super simple toy SMILES (not chemically valid!)
        smiles_chars = "CNO()=[]"
        sequences = []
        for _ in range(num_samples):
            length = random.randint(10, 50)
            seq = ''.join(random.choices(smiles_chars, k=length))
            sequences.append(seq)
    else:
        raise ValueError(f"Unknown seq_type: {seq_type}")

    return sequences


# ============================================================================
# Training
# ============================================================================

def train(
    model,
    diffusion,
    train_loader,
    optimizer,
    scheduler,
    device,
    epoch,
    log_interval=10,
):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    start_time = time.time()

    for batch_idx, x_0 in enumerate(train_loader):
        x_0 = x_0.to(device)

        optimizer.zero_grad()

        # Compute loss
        loss = diffusion.compute_loss(model, x_0)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        # Logging
        if batch_idx % log_interval == 0 and batch_idx > 0:
            avg_loss = total_loss / log_interval
            elapsed = time.time() - start_time
            tokens_per_sec = log_interval * len(x_0) * x_0.size(1) / elapsed
            print(
                f'Epoch {epoch:3d} | Batch {batch_idx:5d}/{len(train_loader):5d} | '
                f'Loss {avg_loss:7.4f} | Tokens/sec {tokens_per_sec:7.0f}'
            )
            total_loss = 0
            start_time = time.time()

    if scheduler is not None:
        scheduler.step()


def main():
    # ========================================================================
    # Configuration
    # ========================================================================
    config = {
        # Data
        'seq_type': 'protein',  # 'protein' or 'smiles'
        'num_samples': 5000,
        'max_length': 128,
        'batch_size': 32,

        # Model
        'n_layer': 6,
        'n_head': 8,
        'n_embd': 256,
        'dropout': 0.1,
        'causal': False,  # Bidirectional for proteins/molecules

        # Diffusion
        'num_timesteps': 1000,
        'noise_schedule': 'cosine',

        # Training
        'epochs': 10,
        'lr': 3e-4,
        'weight_decay': 0.01,
        'warmup_epochs': 1,

        # Misc
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'checkpoints',
        'log_interval': 10,
    }

    print("="*80)
    print("Diffusion Language Model Training")
    print("="*80)
    print(f"Device: {config['device']}")
    print(f"Sequence type: {config['seq_type']}")
    print()

    # ========================================================================
    # Create toy dataset
    # ========================================================================
    print("Creating toy dataset...")
    sequences = create_toy_dataset(config['num_samples'], config['seq_type'])
    print(f"Generated {len(sequences)} sequences")
    print(f"Example sequence: {sequences[0]}")
    print()

    # Tokenizer
    tokenizer = SimpleTokenizer()
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Mask token ID: {tokenizer.mask_token_id}")
    print()

    # Dataset and dataloader
    dataset = ProteinDataset(sequences, tokenizer, config['max_length'])
    train_loader = DataLoader(
        dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True if config['device'] == 'cuda' else False
    )

    # ========================================================================
    # Create model and diffusion
    # ========================================================================
    print("Creating model...")
    model = DiffusionTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=config['max_length'],
        n_layer=config['n_layer'],
        n_head=config['n_head'],
        n_embd=config['n_embd'],
        dropout=config['dropout'],
        causal=config['causal'],
    ).to(config['device'])

    diffusion = D3PM(
        num_timesteps=config['num_timesteps'],
        vocab_size=tokenizer.vocab_size,
        noise_schedule=config['noise_schedule']
    )

    # ========================================================================
    # Optimizer and scheduler
    # ========================================================================
    optimizer = AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay'],
        betas=(0.9, 0.95)
    )

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config['epochs'],
        eta_min=config['lr'] / 10
    )

    # ========================================================================
    # Training loop
    # ========================================================================
    print("Starting training...")
    print("="*80)

    os.makedirs(config['save_dir'], exist_ok=True)

    for epoch in range(1, config['epochs'] + 1):
        train(
            model,
            diffusion,
            train_loader,
            optimizer,
            scheduler,
            config['device'],
            epoch,
            config['log_interval']
        )

        # Save checkpoint
        if epoch % 5 == 0 or epoch == config['epochs']:
            checkpoint = {
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'config': config,
            }
            save_path = os.path.join(config['save_dir'], f'checkpoint_epoch_{epoch}.pt')
            torch.save(checkpoint, save_path)
            print(f"Saved checkpoint to {save_path}")

    print("="*80)
    print("Training complete!")


if __name__ == '__main__':
    main()
