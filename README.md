# Indic — Neural Machine Translation for Indian Regional Languages

A Transformer-based multilingual NMT engine built from scratch in PyTorch, supporting English → Telugu, Tamil, and Hindi translation.

---

## Results

| Language Pair | BLEU Score |
|---------------|------------|
| English → Telugu | 16.78 |
| English → Tamil | 11.71 |
| English → Hindi | 6.45 |

> BLEU 10–20 is considered reasonable for low-resource student models. Google Translate achieves ~35 on the same pairs with 1000× more data.

---

## Architecture

- Transformer encoder-decoder (2 layers, 4 heads, d_model=128)
- Shared multilingual SentencePiece BPE tokenizer (32k vocab)
- Language tag routing (`<2te>`, `<2ta>`, `<2hi>`)
- Multi-head scaled dot-product attention
- Greedy decoding with repetition penalty at inference

---

## Setup

```bash
git clone https://github.com/yourusername/indic-nmt
cd indic-nmt
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

---

## Usage

### Train
```bash
python train.py
```
Trains on OPUS-100 (20k samples per language pair). Saves checkpoint to `checkpoints/best_model.pt`.  
For faster training, use Google Colab with a T4 GPU.

### Evaluate (BLEU)
```bash
python evaluate.py
```

### Interactive CLI demo
```bash
python demo.py
```
Type English text, type `switch` to change target language, type `quit` to exit.

### Web interface
```bash
python app.py
```
Open `http://localhost:7860` in Chrome or Edge.  
Features: text translation, microphone speech input (Web Speech API).

### Attention heatmap
```bash
python visualize.py
```
Generates `attention_heatmap.png` showing cross-attention weights.

---

## Training Details

| Parameter | Value |
|-----------|-------|
| Dataset | OPUS-100 (Helsinki-NLP) |
| Samples | 20,000 per language pair (60,000 total) |
| Epochs | 12 |
| Batch size | 64 |
| Optimizer | Adam (lr=3e-4, β₁=0.9, β₂=0.98) |
| Hardware | Google Colab T4 GPU |
| Training time | ~1 hour |

---

## Dataset

Trained on [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100), a multilingual parallel corpus covering 100 language pairs. Three subsets used:

- `en-te` — English ↔ Telugu
- `en-ta` — English ↔ Tamil  
- `en-hi` — English ↔ Hindi

---

## Requirements
torch
sentencepiece
datasets
sacrebleu
transformers
flask
matplotlib

Install all:
```bash
pip install torch sentencepiece datasets sacrebleu transformers flask matplotlib
```

---

## Limitations

- Hindi scores lower due to noisy software-localization strings in OPUS-100 training data
- Small model (d_model=128, 2 layers) — larger models would improve quality significantly
- Greedy decoding — beam search would give better translations
- English → Indic only (no reverse direction)

---

## Future Work

- Beam search decoding (+2–4 BLEU)
- Scale to d_model=512, 6 layers
- Fine-tune on AI4Bharat IndicCorp for cleaner data
- Add reverse translation (Indic → English)
- Deploy as public web app

---

## References

- Vaswani et al., "Attention Is All You Need," NeurIPS 2017
- Johnson et al., "Google's Multilingual NMT System," TACL 2017
- Tiedemann, "Parallel Data, Tools and Interfaces in OPUS," LREC 2012
- Kudo & Richardson, "SentencePiece," EMNLP 2018
