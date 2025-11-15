"""
Quick example demonstrating the full diffusion language model workflow.

This script trains a tiny model on a handful of sequences and generates new ones.
Perfect for understanding the concepts without waiting for full training.
"""

import torch
from model import DiffusionTransformer
from diffusion import D3PM
from train import SimpleTokenizer

def main():
    print("="*80)
    print("Diffusion Language Model - Quick Example")
    print("="*80)
    print()

    # ========================================================================
    # Setup
    # ========================================================================
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}\n")

    # Create tokenizer
    tokenizer = SimpleTokenizer()
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Vocabulary: {tokenizer.vocab[:20]}...\n")

    # ========================================================================
    # Create tiny model
    # ========================================================================
    model = DiffusionTransformer(
        vocab_size=tokenizer.vocab_size,
        block_size=64,      # Short sequences
        n_layer=4,          # Tiny model
        n_head=4,
        n_embd=128,
        dropout=0.1,
        causal=False,       # Bidirectional
    ).to(device)

    diffusion = D3PM(
        num_timesteps=100,  # Fewer steps for quick demo
        vocab_size=tokenizer.vocab_size,
        noise_schedule='cosine'
    )

    print(f"Model size: {model.get_num_params() / 1e6:.2f}M parameters\n")

    # ========================================================================
    # Create toy training data
    # ========================================================================
    # Simple protein sequences
    sequences = [
        "MKLNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
        "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMN",
        "DEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQ",
        "GHIKLMNPQRSTVWYACDEFGHIKLMNPQRST",
        "KLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
    ] * 20  # Repeat to have ~100 samples

    # Tokenize
    max_length = 64
    tokens = tokenizer.batch_encode(sequences, max_length=max_length).to(device)
    print(f"Training sequences: {len(sequences)}")
    print(f"Example: {sequences[0]}\n")

    # ========================================================================
    # Training
    # ========================================================================
    print("Training for 100 steps...")
    print("-"*80)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    for step in range(100):
        # Sample random batch
        idx = torch.randint(0, len(tokens), (8,))  # batch size 8
        x_0 = tokens[idx]

        # Compute loss
        loss = diffusion.compute_loss(model, x_0)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 20 == 0:
            print(f"Step {step:3d} | Loss: {loss.item():.4f}")

    print("\nTraining complete!\n")

    # ========================================================================
    # Generation
    # ========================================================================
    print("="*80)
    print("Generating new sequences...")
    print("="*80)

    model.eval()
    with torch.no_grad():
        # Generate 5 new sequences
        samples = diffusion.sample(
            model,
            shape=(5, max_length),
            device=device,
            temperature=1.0
        )

    # Decode and print
    for i, sample in enumerate(samples):
        seq = tokenizer.decode(sample.cpu().tolist())
        # Clean up
        seq = seq.replace(tokenizer.pad_token, '').replace(tokenizer.mask_token, '')
        print(f"Generated {i+1}: {seq}")

    print()

    # ========================================================================
    # Visualize denoising process
    # ========================================================================
    print("="*80)
    print("Denoising trajectory (every 20 steps):")
    print("="*80)

    model.eval()
    with torch.no_grad():
        # Generate with trajectory
        samples, trajectory = diffusion.sample(
            model,
            shape=(1, max_length),
            device=device,
            temperature=1.0,
            return_trajectory=True
        )

    # Show denoising steps
    for t_idx, step in enumerate(trajectory[::20]):  # Every 20th step
        seq = tokenizer.decode(step[0].cpu().tolist())
        # Replace mask with ? for visualization
        seq = seq.replace(tokenizer.mask_token, '?').replace(tokenizer.pad_token, '')
        timestep = len(trajectory) - 1 - (t_idx * 20)
        print(f"t={timestep:3d}: {seq[:60]}")

    print()
    print("="*80)
    print("Done! 🎉")
    print("="*80)


if __name__ == '__main__':
    main()
