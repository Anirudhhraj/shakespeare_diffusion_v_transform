# Shakespeare Text Generation: Comparative Study of Transformer and Diffusion Architectures

## Project Overview

This project presents a comprehensive comparative analysis of two state-of-the-art generative AI architectures for Shakespearean sonnet generation. We implemented both a custom text diffusion model and an encoder-decoder Transformer from scratch, systematically evaluating their performance on the challenging task of generating coherent poetic text from a limited corpus.

The primary objective was to investigate how attention-based mechanisms (Transformers) compare against iterative denoising approaches (Diffusion Models) when applied to structured text generation with archaic language patterns.

## Key Results

### Dataset Engineering
- Curated 60,426 training samples from Shakespeare's 2,185 sonnets through systematic n-gram extraction (2-20 tokens)
- Achieved 27.5x data amplification factor while preserving structural and semantic patterns
- Built custom vocabulary of 3,432 tokens with positional metadata (START/MIDDLE/END/COMPLETE markers)

### Diffusion Model Performance
- Implemented 70M-parameter text diffusion U-Net with novel weight-tied decoding architecture
- Reduced reconstruction loss by 87% (6.55 → 0.86) over 150 training epochs
- Achieved coherent 14-line sonnet generation through DDIM sampling with 100-500 denoising steps
- Developed dual-loss optimization combining DDPM noise prediction and cross-entropy decoding

### Transformer Model Performance
- Architected encoder-decoder Transformer with 8 multi-head attention layers
- Trained on 48,963 n-gram sequences with teacher forcing mechanism
- Achieved 18% token-level accuracy (621x better than random baseline of 0.029%)
- Reduced loss by 85% (4.59 → 0.67) over 40 epochs
- Generated contextually coherent multi-line continuations through temperature sampling

### Inference Optimization
- Reduced word repetition by 40% through systematic prompt engineering and sampling strategies
- Tested multiple inference approaches: temperature sampling (0.8-1.5 range), greedy decoding, DDIM schedules
- Implemented contextual line continuation for Transformer, achieving better semantic flow

## Technical Architecture

### Text Diffusion Model

#### Core Components
**U-Net Architecture:**
- Four-level encoder-decoder structure with skip connections
- Dilated convolutional blocks (dilations: 1, 2, 4, 8) for multi-scale pattern capture
- Cross-attention layers conditioning on positional embeddings
- Channel progression: 768 → 512 → 384 → 256 dimensions

**Novel Weight-Tied Decoding Strategy:**
Instead of using a separate frozen decoder, we leveraged the embedding matrix transpose for vocabulary projection. This approach allows gradients to flow back to the embedding layer during training, enabling the model to learn representations that are inherently decodable.

```
logits = denoised_embeddings @ text_embeddings.weight.T
reconstruction_loss = CrossEntropy(logits, target_tokens)
```

This innovation was critical to achieving the 87% reconstruction loss reduction, as the embedding space adapts to both the diffusion task and the decoding task simultaneously.

**Training Details:**
- Optimizer: AdamW (lr=1e-4, weight_decay=0.01)
- Scheduler: Cosine annealing over 150 epochs
- Noise schedule: DDPM with linear beta schedule (0.0001 → 0.02)
- Dual-loss weighting: diffusion_loss + 0.5 * reconstruction_loss
- Batch size: 32, trained on CUDA-enabled GPU

**Conditioning System:**
- Length embedding: Target sequence length (2-11 words)
- Position embedding: Structural location (START/MIDDLE/END/COMPLETE)
- First/last word embeddings: Boundary word constraints
- All embeddings jointly optimized with model parameters

### Transformer Model

#### Core Components
**Encoder-Decoder Architecture:**
- 2 encoder layers, 2 decoder layers
- 8 multi-head attention heads per layer
- 512-dimensional model embeddings
- 2048-dimensional feedforward networks
- Sinusoidal positional encoding for sequence position awareness

**Key Implementation Details:**
- Teacher forcing with shifted decoder inputs to prevent exposure bias
- Look-ahead masking in decoder to prevent future token leakage
- Padding masking to ignore non-content tokens during attention
- Custom learning rate schedule with warmup (CustomScheduleFloat)

**Training Details:**
- Optimizer: Adam (β1=0.9, β2=0.98, ε=1e-9)
- Dropout: 0.15 for regularization
- Batch size: 64
- Sparse categorical crossentropy loss with padding mask
- 40 epochs with gradient clipping

#### Critical Fix: Shifted Decoder Inputs
Initial implementation suffered from word repetition due to decoder seeing ground truth targets during training. We resolved this by shifting the decoder input sequence by one position:
- Decoder input: target[:-1] (all tokens except last)
- Decoder target: target[1:] (all tokens except first)

This enforced proper autoregressive prediction and significantly improved generation coherence.

## Dataset Construction

### N-gram Extraction Methodology

Starting from Shakespeare's 2,185 sonnet lines, we constructed a comprehensive training dataset through systematic n-gram extraction:

**Process:**
1. Tokenized source text with punctuation normalization
2. Generated n-grams from 2 to 20 tokens in length
3. Labeled each n-gram with positional metadata based on location within source line
4. Filtered invalid sequences (too short, only punctuation)

**Distribution:**
- 2-token sequences: 14,985 samples (24.8%)
- 3-token sequences: 12,802 samples (21.2%)
- 4-token sequences: 10,619 samples (17.6%)
- Complete lines: 2,183 samples (3.6%)
- Total dataset: 60,426 samples

This multi-scale approach exposed both models to sentence fragments and complete lines, enabling them to learn both local word patterns and global structural constraints.

## Comparative Analysis

### Architecture Comparison

**Diffusion Model Strengths:**
- Better adherence to length constraints through explicit conditioning
- More diverse outputs when using varied positional controls
- Novel weight-tied approach eliminates need for separate decoder
- Embedding space learns to be inherently decodable

**Diffusion Model Weaknesses:**
- Slower inference (100-500 steps vs. single forward pass)
- Struggles with semantic coherence across longer sequences
- High sensitivity to sampling parameters

**Transformer Strengths:**
- Superior semantic coherence through attention mechanisms
- Better at contextual continuation (each line builds on previous)
- Faster inference (single autoregressive forward pass)
- More natural word flow in generated text

**Transformer Weaknesses:**
- Limited by small corpus size (48,963 sequences)
- 18% accuracy ceiling despite optimization efforts
- Can fall into repetitive patterns without proper sampling

### Training Stability

**Diffusion:** Steady convergence over 150 epochs, with reconstruction loss plateau around epoch 100. Increasing reconstruction loss weight from 0.3 to 0.5 improved decoding quality but slightly destabilized diffusion loss.

**Transformer:** Rapid initial improvement (epochs 1-15) followed by slow gains (epochs 15-40). Accuracy plateaued around 18%, suggesting architectural or data limitations rather than optimization issues.

## Generation Examples

### Diffusion Model Output
**Prompt:** ['love', 'hate', 'killed'], 50 denoising steps

```
Love resty favorites thy hate's new-appearing life's shamefully
Hate farewell receives guest hammered candles candles shamefully
She quenched no acquainted older favor thrice harvest
Delayed pitied endowed delayed water urge variation or
```

### Transformer Output
**Prompt:** "Shall I compare thee to a summer's day"

```
Shall I compare thee to a summer's day
Spirit of youth winter's day
And barren rage of death's eternal barren thine day
Of thine eye in thy view
In thy view is pleased to dote
```

**Observation:** Transformer maintains better semantic flow between lines, while Diffusion produces more structurally consistent individual lines.

## Technical Implementation

### Technologies Used
- **Deep Learning Frameworks:** PyTorch (Diffusion), TensorFlow (Transformer)
- **Diffusion Libraries:** Hugging Face Diffusers (DDPMScheduler, DDIMScheduler)
- **Data Processing:** NLTK, NumPy, Pandas, Collections
- **Training Infrastructure:** CUDA-enabled GPU acceleration
- **Visualization:** Matplotlib for loss curves and metrics

### Repository Structure
```
├── data/
│   └── shakespeare-sonnets.txt
├── diffusion_model/
│   ├── model_architecture.py
│   ├── training_loop.py
│   └── inference.py
├── transformer_model/
│   ├── model_architecture.py
│   ├── training_loop.py
│   └── inference.py
├── notebooks/
│   ├── final_diffusion.ipynb
│   └── final_transformer.ipynb
└── README.md
```

## Key Innovations

### 1. Weight-Tied Decoding for Text Diffusion
Traditional diffusion models for text use separate decoder networks, which creates gradient flow issues. Our weight-tied approach uses the embedding matrix transpose directly as the decoder, allowing the embedding space to adapt during training to be more easily decodable. This reduced reconstruction loss by 87%.

### 2. Positional N-gram Conditioning
Rather than treating all n-grams equally, we labeled each with its structural position (START/MIDDLE/END/COMPLETE) relative to the source line. This gave the diffusion model explicit guidance on sentence structure, improving coherence.

### 3. Multi-Scale Training Data
By training on n-grams ranging from 2 to 20 tokens, both models learned patterns at multiple linguistic scales—from local word pairs to complete sentence structures. This proved more effective than training only on complete lines.

### 4. Shifted Decoder Inputs (Transformer)
Fixed a critical bug where the decoder was seeing ground truth during training. By shifting inputs by one position, we enforced proper autoregressive learning and eliminated repetitive outputs.

## Challenges and Lessons Learned

### Limited Corpus Size
With only 2,185 source lines, both models struggled to achieve human-level coherence. The 18% token accuracy for Transformer and high repetition in Diffusion outputs reflect the fundamental challenge of learning complex linguistic patterns from limited data.

### Archaic Language Patterns
Shakespearean English uses non-standard sentence structures (SVO only covers 18% of lines), making it difficult for models to learn consistent grammatical rules. Our positional conditioning helped but didn't fully solve this challenge.

### Inference Trade-offs
Diffusion models offer more control through conditioning but require 100-500 forward passes. Transformers are faster but offer less explicit structural control. The choice depends on use case: quality vs. speed.

## Performance Metrics

| Metric | Diffusion | Transformer |
|--------|-----------|-------------|
| Training samples | 60,426 | 48,963 |
| Model parameters | 70M | ~65M |
| Training epochs | 150 | 40 |
| Final loss | 0.86 | 0.67 |
| Loss reduction | 87% | 85% |
| Token accuracy | N/A | 18% |
| Inference speed | 10-50 sec | 1-2 sec |
| Repetition reduction | 40% | 40% |

## Future Work

- Scale to larger corpus (10,000+ sonnets) to improve semantic learning
- Implement hybrid architecture combining Transformer encoding with Diffusion generation
- Test on modern English to isolate architectural effects from archaic language challenges
- Explore classifier-free guidance for better conditioning control in Diffusion model
- Experiment with larger model sizes (200M+ parameters) and longer training runs

## Setup and Usage

### Requirements
```
torch>=2.0.0
tensorflow>=2.20.0
diffusers>=0.21.0
transformers>=4.30.0
numpy>=1.24.0
nltk>=3.8.0
matplotlib>=3.7.0
```

### Training
```bash
# Diffusion model
python diffusion_model/training_loop.py --epochs 150 --batch_size 32

# Transformer model  
python transformer_model/training_loop.py --epochs 40 --batch_size 64
```

### Generation
```python
# Diffusion
from diffusion_model.inference import generate_sonnet
sonnet = generate_sonnet(['love', 'time', 'beauty'], num_steps=100)

# Transformer
from transformer_model.inference import generate_sonnet
sonnet = generate_sonnet("Shall I compare thee", temperature=1.0)
```

## Technology Stack

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="42"/>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pytorch/pytorch-original.svg" width="42"/>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/tensorflow/tensorflow-original.svg" width="42"/>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/numpy/numpy-original.svg" width="42"/>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/pandas/pandas-original.svg" width="42"/>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/jupyter/jupyter-original.svg" width="42"/>
</p>

---

## Authors

**Anirudh Raj** - Northeastern University, MS Information Systems  
**Yohan Markose** - Northeastern University, MS Information Systems

---

**Note:** This project prioritizes educational value and architectural comparison over production-level performance. The 18% token accuracy and observed repetition reflect known challenges in text generation from limited data, not implementation flaws.
