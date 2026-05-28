# Indic Neural Machine Translation

A Transformer-based NMT engine for Indian regional languages.

## Supported Language Pairs
| Pair | Dataset |
|------|---------|
| English → Telugu | OPUS-100 |
| English → Tamil | OPUS-100 |
| English → Hindi | OPUS-100 |

## Architecture
- Transformer encoder-decoder (2 layers, 4 heads, d_model=128)
- Multilingual SentencePiece BPE tokenizer (32k vocab)
- Multi-head scaled dot-product attention
- Greedy decoding at inference

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

**Train:**
```bash
python train.py
```

**Evaluate (BLEU):**
```bash
python evaluate.py
```

**Interactive demo:**
```bash
python demo.py
```

**Attention heatmap:**
```bash
python visualize.py
```

## Results
| Pair | BLEU |
|------|------|
| en→te | TBD |
| en→ta | TBD |
| en→hi | TBD |

## Project Structure
```
indic-nmt/
├── model.py        # Transformer architecture
├── tokenizer.py    # SentencePiece multilingual tokenizer
├── train.py        # Training pipeline
├── evaluate.py     # BLEU evaluation
├── demo.py         # Interactive translation
├── visualize.py    # Attention heatmap
└── checkpoints/    # Saved models
```