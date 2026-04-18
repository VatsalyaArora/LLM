# Simple Transformer LLM
A character-level GPT-style language model trained on Wikipedia data, implemented in PyTorch with CUDA acceleration.

## Features
* **Architecture**: Decoder-only Transformer with Multi-Head Attention.
* **Performance**: Optimized for GPU training (30% to 99% utilization).
* **Interactive Mode**: Includes a Chat/Inference loop to generate text from prompts.

## Architecture Specs
* **Embedding Dimension**: 384
* **Heads**: 6
* **Layers**: 6
* **Block Size**: 256

## How to Run
1. Ensure `torch` and `cuda` are installed.
2. Place your text data in `input.txt`.
3. Set `TRAIN_MODE = True` in `Model.py` for the first run.
4. Run `python Model.py`.