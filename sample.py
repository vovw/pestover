"""
Sampling script for Diffusion Language Model

Generates new protein sequences or SMILES strings using trained model.
"""

import torch
import argparse
from model import DiffusionTransformer
from diffusion import D3PM
from train import SimpleTokenizer


def load_model(checkpoint_path, device='cpu'):
    """Load model from checkpoint"""
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint['config']

    # Create tokenizer
    tokenizer = SimpleTokenizer()

    # Create model
    model = DiffusionTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=config['max_length'],
        n_layer=config['n_layer'],
        n_head=config['n_head'],
        n_embd=config['n_embd'],
        dropout=0.0,  # No dropout during inference
        causal=config['causal'],
    ).to(device)

    # Load weights
    model.load_state_dict(checkpoint['model'])
    model.eval()

    # Create diffusion
    diffusion = D3PM(
        num_timesteps=config['num_timesteps'],
        vocab_size=tokenizer.vocab_size,
        noise_schedule=config['noise_schedule']
    )

    print(f"Model loaded from epoch {checkpoint['epoch']}")
    return model, diffusion, tokenizer, config


def sample_sequences(
    model,
    diffusion,
    tokenizer,
    num_samples=10,
    seq_length=128,
    temperature=1.0,
    device='cpu',
    show_trajectory=False
):
    """
    Generate new sequences from the model.

    Args:
        model: Trained DiffusionTransformer
        diffusion: D3PM instance
        tokenizer: SimpleTokenizer
        num_samples: Number of sequences to generate
        seq_length: Length of each sequence
        temperature: Sampling temperature (higher = more random)
        device: Device to run on
        show_trajectory: If True, show denoising trajectory
    """
    print(f"Generating {num_samples} sequences...")
    print(f"Temperature: {temperature}")
    print("="*80)

    with torch.no_grad():
        # Generate samples
        if show_trajectory:
            samples, trajectory = diffusion.sample(
                model,
                shape=(num_samples, seq_length),
                device=device,
                temperature=temperature,
                return_trajectory=True
            )
        else:
            samples = diffusion.sample(
                model,
                shape=(num_samples, seq_length),
                device=device,
                temperature=temperature,
                return_trajectory=False
            )

    # Decode and print
    for i, sample in enumerate(samples):
        seq = tokenizer.decode(sample.cpu().tolist())
        # Remove padding
        seq = seq.replace(tokenizer.pad_token, '').replace(tokenizer.mask_token, '')
        print(f"Sample {i+1:2d}: {seq}")

    if show_trajectory:
        print("\n" + "="*80)
        print("Denoising trajectory for first sample:")
        print("="*80)
        # Show every 100th step
        for t_idx, step in enumerate(trajectory[::100]):
            seq = tokenizer.decode(step[0].tolist())
            seq = seq.replace(tokenizer.pad_token, '').replace(tokenizer.mask_token, '?')
            timestep = len(trajectory) - 1 - (t_idx * 100)
            print(f"t={timestep:4d}: {seq[:80]}")


def conditional_sample(
    model,
    diffusion,
    tokenizer,
    prefix,
    num_samples=5,
    seq_length=128,
    temperature=1.0,
    device='cpu'
):
    """
    Generate sequences conditioned on a prefix (motif-based generation).

    This is a simplified version - for true conditional generation,
    you'd need to modify the diffusion process to preserve the prefix.

    Args:
        model: Trained model
        diffusion: D3PM instance
        tokenizer: SimpleTokenizer
        prefix: String prefix to condition on
        num_samples: Number of samples to generate
        seq_length: Total sequence length
        temperature: Sampling temperature
        device: Device
    """
    print(f"Generating {num_samples} sequences with prefix: '{prefix}'")
    print("="*80)

    # Encode prefix
    prefix_tokens = tokenizer.encode(prefix)
    prefix_length = len(prefix_tokens)

    with torch.no_grad():
        # Generate full sequences
        samples = diffusion.sample(
            model,
            shape=(num_samples, seq_length),
            device=device,
            temperature=temperature,
            return_trajectory=False
        )

        # Replace prefix (simple approach - not truly conditional)
        for i in range(num_samples):
            samples[i, :prefix_length] = torch.tensor(prefix_tokens, device=device)

    # Decode and print
    for i, sample in enumerate(samples):
        seq = tokenizer.decode(sample.cpu().tolist())
        seq = seq.replace(tokenizer.pad_token, '').replace(tokenizer.mask_token, '')
        print(f"Sample {i+1:2d}: {seq}")


def main():
    parser = argparse.ArgumentParser(description='Sample from diffusion language model')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/checkpoint_epoch_10.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='Number of sequences to generate')
    parser.add_argument('--seq_length', type=int, default=128,
                        help='Length of generated sequences')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature (higher = more random)')
    parser.add_argument('--show_trajectory', action='store_true',
                        help='Show denoising trajectory')
    parser.add_argument('--prefix', type=str, default=None,
                        help='Prefix for conditional generation')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')

    args = parser.parse_args()

    # Set device
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    # Load model
    model, diffusion, tokenizer, config = load_model(args.checkpoint, device)

    # Generate samples
    if args.prefix:
        conditional_sample(
            model, diffusion, tokenizer,
            prefix=args.prefix,
            num_samples=args.num_samples,
            seq_length=args.seq_length,
            temperature=args.temperature,
            device=device
        )
    else:
        sample_sequences(
            model, diffusion, tokenizer,
            num_samples=args.num_samples,
            seq_length=args.seq_length,
            temperature=args.temperature,
            device=device,
            show_trajectory=args.show_trajectory
        )


if __name__ == '__main__':
    main()
