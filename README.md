# Transformer from Scratch: Academic Mini-Project

A modular, pure PyTorch implementation of the "Attention Is All You Need" paper. This project is designed to run efficiently on CPU-only hardware for educational purposes.

## 1. Project Overview
The goal of this project is to implement the Transformer architecture without using high-level libraries like Hugging Face. To demonstrate its capability, the model is trained on a **Sequence Reversal Task** (e.g., Input: `[3, 4, 5]` -> Output: `[5, 4, 3]`).

### Model Specifications (CPU Optimized)
- **Model Dimension ($d_{model}$):** 128
- **Attention Heads:** 4
- **Layers:** 2 Encoder, 2 Decoder
- **Feed-Forward Dim:** 512
- **Device:** CPU

---

## 2. Architecture Components



### Core Modules
- **`model/attention.py`**: Implements Multi-Head Attention using the Scaled Dot-Product formula:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
- **`model/positional_encoding.py`**: Injects sequence order using sine and cosine functions, allowing the model to understand the relative position of tokens.
- **`model/transformer.py`**: The "Glue" code that manages the Encoder-Decoder stacks and masking logic.
- **`data/dataset.py`**: A synthetic data generator that creates random sequences for the reversal task.

---

## 3. Getting Started

### Prerequisites
- Python 3.8+
- PyTorch

### Installation
1. Clone or create the project directory.
2. Install requirements:
   ```bash
   pip install torch