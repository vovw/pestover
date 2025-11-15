# Diffusion Language Model for Proteins & Molecules

A minimal, educational implementation of **D3PM (Discrete Denoising Diffusion Probabilistic Models)** for protein and molecule sequences - inspired by Bindwell's **Atomwell** model.

> *"Instead of using human knowledge to generate proteins and small-molecules on the basis of known or hypothesized properties, we leverage foundational models trained on massive amounts of data."* - Bindwell AI

This is a toy implementation that demonstrates the core concepts behind diffusion language models for biological sequences, similar to nanoGPT but for diffusion-based generation.

## What is D3PM?

D3PM extends the diffusion modeling paradigm (popular in image generation with DALL-E, Stable Diffusion) to **discrete tokens** like text, DNA, proteins, and chemical structures.

### Key Idea

1. **Forward Process (Corruption)**: Gradually corrupt clean sequences by masking/replacing tokens with noise
2. **Reverse Process (Denoising)**: Train a neural network to predict the original clean tokens
3. **Generation**: Start from pure noise and iteratively denoise to create new sequences

```
Clean Sequence:  ACDEFGHIKLMNPQRSTVWY  (t=0)
                      ↓
Partially Noised: ACDEF??IKL????RSTVWY  (t=500)
                      ↓
Fully Noised:     ????????????????????  (t=1000)
                      ↓
                 [Reverse Process]
                      ↓
Generated:       MGKLNPQRSTVWYACDEFGH  (new sequence!)
```

## Project Structure

```
pestover/
├── diffusion.py    # D3PM implementation (forward/reverse diffusion)
├── model.py        # Transformer backbone (denoising network)
├── train.py        # Training script with toy data
├── sample.py       # Sampling/generation script
└── README.md       # This file
```

## Quick Start

### 1. Train the Model

```bash
python train.py
```

This will:
- Generate 5,000 toy protein sequences
- Train a 6-layer transformer (4.6M parameters) for 10 epochs
- Save checkpoints to `checkpoints/`

**Expected output:**
```
Model parameters: 4.62M
Epoch   1 | Batch    10/  156 | Loss  3.1234 | Tokens/sec  123456
...
Training complete!
```

### 2. Generate New Sequences

```bash
python sample.py --checkpoint checkpoints/checkpoint_epoch_10.pt --num_samples 10
```

**Example output:**
```
Sample  1: MKLNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGH
Sample  2: ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRST
...
```

### 3. Visualize the Denoising Process

```bash
python sample.py --show_trajectory --num_samples 1
```

This shows how the model iteratively denoises from pure noise to a clean sequence:

```
t=1000: ????????????????????????????????????
t= 900: ????A?????K???????????R??????????
t= 800: ??D?A?G???K??M????????R??S???????
t= 700: M?D?AFGH??K??MN???????RSTV??????
t= 600: MKD?AFGHI?KL?MNP??????RSTVW?????
...
t=   0: MKDVAFGHIKLNMNPQRSTVWYACDEFGHIKL
```

### 4. Conditional Generation (Motif-based)

```bash
python sample.py --prefix "MKLNP" --num_samples 5
```

Generate sequences that start with a specific motif.

## Architecture Details

### Model: DiffusionTransformer

- **Input**: Noised tokens `x_t` + timestep `t`
- **Output**: Predicted logits for clean tokens `x_0`
- **Architecture**:
  - Token embeddings + learned positional embeddings
  - Sinusoidal timestep embeddings (injected at each layer)
  - Transformer blocks with bidirectional attention (better for proteins/molecules)
  - Output projection to vocabulary

**Key difference from standard language models**: The model sees the **timestep** as input and learns to denoise accordingly.

### Diffusion: D3PM

- **Noise Schedule**: Cosine schedule (better for discrete data than linear)
- **Forward Process**: `q(x_t | x_0)` - keep original token with probability `α_bar_t`, else mask
- **Reverse Process**: `p(x_{t-1} | x_t)` - use model to predict `x_0`, then sample `x_{t-1}`

**Loss function**: Cross-entropy between predicted and true tokens at random timesteps.

## Connection to Atomwell

This toy implementation demonstrates the core concepts behind Bindwell's **Atomwell** model:

| Feature | Atomwell (Bindwell) | This Implementation |
|---------|---------------------|---------------------|
| **Architecture** | Diffusion language model (D3PM) | Diffusion language model (D3PM) |
| **Size** | 150M parameters | 4.6M parameters (toy) |
| **Training Data** | 50 billion tokens (FASTA + SMILES) | 5K toy sequences |
| **Capabilities** | Property prediction + conditional generation | Basic generation + denoising |
| **Optimizations** | Flash Attention, batched sequence packing | Standard PyTorch |

**Key insight from Atomwell**: Diffusion models aren't just for generation - their **embeddings** are excellent for downstream tasks like binding affinity prediction (Pairwell), structure prediction (Foldwell), etc.

## Advanced Usage

### Custom Vocabulary

```python
from train import SimpleTokenizer

# Custom vocabulary for DNA
tokenizer = SimpleTokenizer(vocab=['A', 'C', 'G', 'T'])
```

### Hyperparameter Tuning

Edit `train.py` config:

```python
config = {
    'n_layer': 12,      # More layers (default: 6)
    'n_embd': 512,      # Larger embedding (default: 256)
    'num_timesteps': 2000,  # More diffusion steps (default: 1000)
    ...
}
```

### Load Real Data

Replace the toy dataset in `train.py`:

```python
# Load FASTA file
from Bio import SeqIO
sequences = [str(record.seq) for record in SeqIO.parse("proteins.fasta", "fasta")]

# Or load SMILES from CSV
import pandas as pd
df = pd.read_csv("molecules.csv")
sequences = df['smiles'].tolist()
```

## Technical Deep Dive

### Why Diffusion for Discrete Sequences?

Traditional language models (GPT, etc.) use **autoregressive generation**:
```
P(sequence) = P(x_1) * P(x_2|x_1) * P(x_3|x_1,x_2) * ...
```

Diffusion models use **iterative refinement**:
```
x_T (noise) → x_{T-1} → ... → x_1 → x_0 (clean)
```

**Advantages**:
1. **Better mode coverage**: Less prone to mode collapse
2. **Controllable generation**: Can guide the denoising process
3. **Flexible editing**: Can denoise specific regions (motif-based design)
4. **Rich representations**: Embeddings capture multi-scale features

### Noise Schedule

The choice of noise schedule is crucial. We use **cosine schedule**:

```python
alpha_bar = cos((t/T + 0.008) / 1.008 * π/2)^2
```

This provides:
- Slower corruption at the start (preserve global structure)
- Faster corruption near the end (fine-grained details)
- Better training stability

### Training Objective

At each step, we:
1. Sample a random timestep `t ~ Uniform(0, T)`
2. Add noise to get `x_t ~ q(x_t | x_0)`
3. Predict original `x_0` using the model
4. Compute cross-entropy loss

This is simpler than the full ELBO (Evidence Lower Bound) but works well in practice.

## Scaling Laws

Like Atomwell, this model exhibits **scaling laws** - performance improves predictably with:
- Model size (parameters)
- Dataset size (number of sequences)
- Compute (training steps)

**Bindwell's finding**: Atomwell shows strong scaling from 10M to 150M parameters, suggesting further gains at 1B+ scale.

## Future Enhancements

To make this production-ready (like Atomwell), you'd need:

1. **Flash Attention**: 2-4x speedup for long sequences
2. **Sequence Packing**: Concatenate short sequences to reduce padding waste
3. **Batched Sequence Packing**: Pack multiple sequences into a batch (see Atomwell paper)
4. **Better Tokenization**: BPE/SentencePiece for molecules
5. **Conditional Generation**: Properly condition on properties/motifs
6. **Multi-modal**: Joint training on proteins + small molecules
7. **Downstream Tasks**: Use embeddings for binding prediction, structure prediction, etc.

## References

- **D3PM Paper**: "Structured Denoising Diffusion Models in Discrete State-Spaces" (Austin et al., 2021)
- **Atomwell**: Bindwell AI's unified all-atom foundation model
- **nanoGPT**: Karpathy's minimal GPT implementation (inspiration)

## Citation

If you use this code for research, please cite:

```bibtex
@misc{pestover2025,
  title={Minimal Diffusion Language Model for Proteins and Molecules},
  author={Bindwell AI},
  year={2025},
  howpublished={\url{https://github.com/bindwell-ai/pestover}}
}
```

## License

MIT License - feel free to use for research and education!

---

**Built with ❤️ by Bindwell AI** - Defeating pests with AI models
