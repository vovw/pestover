"""
Visualize the noise schedule used in D3PM.

This script shows how alpha and alpha_bar change over timesteps,
which controls the corruption process in diffusion.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from diffusion import D3PM


def plot_noise_schedule(num_timesteps=1000, schedules=['linear', 'cosine']):
    """
    Visualize different noise schedules.

    Args:
        num_timesteps: Number of diffusion timesteps
        schedules: List of schedule types to compare
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('D3PM Noise Schedules', fontsize=16, fontweight='bold')

    for schedule_name in schedules:
        # Create diffusion with this schedule
        diffusion = D3PM(
            num_timesteps=num_timesteps,
            vocab_size=32,
            noise_schedule=schedule_name
        )

        timesteps = np.arange(num_timesteps)
        beta = diffusion.beta
        alpha = diffusion.alpha
        alpha_bar = diffusion.alpha_bar

        # Plot beta (noise added at each step)
        axes[0, 0].plot(timesteps, beta, label=schedule_name, linewidth=2)
        axes[0, 0].set_xlabel('Timestep t')
        axes[0, 0].set_ylabel('β_t (noise rate)')
        axes[0, 0].set_title('Noise Rate per Step')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Plot alpha (1 - beta)
        axes[0, 1].plot(timesteps, alpha, label=schedule_name, linewidth=2)
        axes[0, 1].set_xlabel('Timestep t')
        axes[0, 1].set_ylabel('α_t (keep rate)')
        axes[0, 1].set_title('Token Keep Rate per Step')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Plot alpha_bar (cumulative product)
        axes[1, 0].plot(timesteps, alpha_bar, label=schedule_name, linewidth=2)
        axes[1, 0].set_xlabel('Timestep t')
        axes[1, 0].set_ylabel('ᾱ_t (cumulative keep rate)')
        axes[1, 0].set_title('Cumulative Token Keep Rate')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # Plot corruption percentage
        corruption = (1 - alpha_bar) * 100
        axes[1, 1].plot(timesteps, corruption, label=schedule_name, linewidth=2)
        axes[1, 1].set_xlabel('Timestep t')
        axes[1, 1].set_ylabel('Corruption %')
        axes[1, 1].set_title('Expected Corruption Percentage')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('noise_schedule.png', dpi=150, bbox_inches='tight')
    print("Saved noise schedule visualization to 'noise_schedule.png'")


def demonstrate_corruption(sequence="MKLNPQRSTVWY", num_timesteps=1000):
    """
    Show how a sequence gets corrupted at different timesteps.

    Args:
        sequence: Input sequence to corrupt
        num_timesteps: Total number of diffusion steps
    """
    from train import SimpleTokenizer

    print("="*80)
    print("Corruption Demonstration")
    print("="*80)
    print(f"Original sequence: {sequence}")
    print()

    # Create tokenizer and diffusion
    tokenizer = SimpleTokenizer()
    diffusion = D3PM(
        num_timesteps=num_timesteps,
        vocab_size=tokenizer.vocab_size,
        noise_schedule='cosine'
    )

    # Encode sequence
    import torch
    tokens = torch.tensor([tokenizer.encode(sequence)])

    # Show corruption at different timesteps
    timesteps_to_show = [0, 100, 250, 500, 750, 900, 999]

    print("Corruption at different timesteps:")
    print("-"*80)

    for t in timesteps_to_show:
        # Corrupt
        t_tensor = torch.tensor([t])
        corrupted = diffusion.q_sample(tokens, t_tensor)

        # Decode
        corrupted_seq = tokenizer.decode(corrupted[0].tolist())
        corrupted_seq = corrupted_seq.replace(tokenizer.mask_token, '?')

        # Calculate corruption percentage
        alpha_bar = diffusion.alpha_bar[t]
        corruption_pct = (1 - alpha_bar) * 100

        print(f"t={t:4d} (α̅={alpha_bar:.3f}, {corruption_pct:5.1f}% corrupt): {corrupted_seq}")

    print()


if __name__ == '__main__':
    import sys

    # Check if matplotlib is available
    try:
        import matplotlib.pyplot as plt
        plot_noise_schedule()
    except ImportError:
        print("matplotlib not installed. Skipping visualization plot.")
        print("Install with: pip install matplotlib")
        print()

    # Demonstrate corruption (doesn't need matplotlib)
    demonstrate_corruption()
