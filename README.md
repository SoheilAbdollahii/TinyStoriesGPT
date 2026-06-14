# TinyStoriesGPT

A minimal educational implementation of a GPT-style language model trained from scratch on the TinyStories dataset using PyTorch.

This project demonstrates the complete pipeline of building a small autoregressive Transformer language model:

* Loading and preprocessing a dataset
* Training a custom BPE tokenizer
* Creating token sequences for next-token prediction
* Implementing causal self-attention
* Building Transformer blocks
* Training a GPT model from scratch
* Saving model checkpoints
* Generating text from a prompt

The goal of this repository is educational clarity rather than state-of-the-art performance.

---

## Dataset

This project uses the TinyStories dataset:

* Dataset: `roneneldan/TinyStories`
* Source: Hugging Face Datasets

TinyStories contains short stories written in simple language and is commonly used for learning and experimenting with language models.

---

## Model Architecture

### Tokenizer

A Byte Pair Encoding (BPE) tokenizer is trained directly on the TinyStories corpus.

Configuration:

* Vocabulary size: 10,000
* Special tokens:

  * `[UNK]`
  * `[PAD]`
  * `[BOS]`
  * `[EOS]`

---

### GPT Configuration

| Parameter          | Value  |
| ------------------ | ------ |
| Vocabulary Size    | 10,000 |
| Context Length     | 127    |
| Transformer Layers | 4      |
| Attention Heads    | 4      |
| Embedding Size     | 256    |

---

### Components

The model includes:

* Token Embeddings
* Positional Embeddings
* Multi-Head Causal Self-Attention
* Layer Normalization
* Feed Forward Networks (MLP)
* Residual Connections
* Language Modeling Head

---

## Training

The model is trained using:

* Optimizer: AdamW
* Learning Rate: 3e-4
* Batch Size: 64
* Epochs: 1

Loss function:

* Cross Entropy Loss

Training objective:

* Next-token prediction

---

## Project Structure

```text
TinyStoriesGPT/
│
├── TinyStoriesGPT.ipynb
├── tinystories_tokenizer.json
├── tinystories_gpt.pt
├── README.md
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/SoheilAbdollahii/TinyStoriesGPT.git

cd TinyStoriesGPT

python -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

---

## Requirements

Main dependencies:

```text
torch
datasets
tokenizers
tqdm
```

Install manually:

```bash
pip install torch datasets tokenizers tqdm
```

---

## Running

Run the notebook or Python script:

```bash
python train.py
```

The script will:

1. Download TinyStories
2. Train a tokenizer
3. Tokenize the dataset
4. Build training sequences
5. Train the GPT model
6. Save the model
7. Generate sample text

---

## Example Generation

Prompt:

```text
Once upon a time
```

Generated text:

```text
Once upon a time ...
```

(The output will vary because sampling is stochastic.)

---

## Educational Purpose

This implementation is intentionally simple and compact.

Many production-level GPT features are omitted, including:

* Weight tying
* Flash Attention
* Rotary Position Embeddings (RoPE)
* KV Cache
* Mixed Precision Training
* Gradient Checkpointing
* Distributed Training
* Learning Rate Scheduling

The focus is on understanding the core ideas behind GPT models from first principles.

---

## Future Improvements

Possible extensions:

* Add RoPE embeddings
* Implement Flash Attention
* Add validation loss tracking
* Learning rate warmup and cosine decay
* Mixed precision training
* Model checkpointing
* Better text generation controls

  * Temperature
  * Top-k sampling
  * Top-p sampling

---

## License

This project is released for educational and research purposes.
