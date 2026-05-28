"""
train.py — CPU-optimised training for Indic NMT
------------------------------------------------
Target: ~30-60 min total on a mid-range CPU laptop.
Strategy:
  - 2000 samples per language pair  (6000 total)
  - 3 epochs
  - batch size 32 (smaller = less RAM pressure on CPU)
  - torch.compile disabled (not stable on all CPU setups)
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from model import Transformer, Config
from tokenizer import Tokenizer, train_tokenizer
import os
import time

# ─── Hyper-parameters (tuned for CPU speed) ─────────────────────────────────
PAIRS = [
    ("opus100", "en-te"),
    ("opus100", "en-ta"),
    ("opus100", "en-hi"),
]

DEVICE       = torch.device("cpu")   # CPU only
EPOCHS       = 5
BATCH_SIZE   = 32
LR           = 3e-4
MAX_LEN      = 64
MAX_SAMPLES  = 7000
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
# ────────────────────────────────────────────────────────────────────────────


class TranslationDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_len=MAX_LEN):
        self.data = pairs
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        src, tgt = self.data[idx]
        src_ids = self.tok.encode(src)[:self.max_len]
        tgt_ids = self.tok.encode(tgt)[:self.max_len]
        return src_ids, tgt_ids


def collate(batch):
    src_batch, tgt_batch = zip(*batch)
    pad = 0
    max_src = min(max(len(s) for s in src_batch), MAX_LEN)
    max_tgt = min(max(len(t) for t in tgt_batch), MAX_LEN)
    src_pad = torch.tensor(
        [s[:max_src] + [pad] * (max_src - len(s[:max_src])) for s in src_batch]
    )
    tgt_pad = torch.tensor(
        [t[:max_tgt] + [pad] * (max_tgt - len(t[:max_tgt])) for t in tgt_batch]
    )
    return src_pad, tgt_pad


def load_pairs(hf_name, lang_pair, split="train", max_samples=MAX_SAMPLES):
    print(f"  Loading {lang_pair} ({max_samples} samples)...")
    try:
        ds = load_dataset(hf_name, lang_pair, split=f"{split}[:{max_samples}]")
        pairs = []
        for ex in ds:
            t = ex["translation"]
            keys = list(t.keys())
            if len(keys) == 2:
                l2_tag = f"<2{keys[1]}>"
                pairs.append((l2_tag + " " + t[keys[0]], t[keys[1]]))
        print(f"    → {len(pairs)} pairs loaded")
        return pairs
    except Exception as e:
        print(f"    Skipping {lang_pair}: {e}")
        return []


def train_epoch(model, loader, optimizer, criterion, epoch, total_epochs):
    model.train()
    total_loss = 0
    log_every = max(1, len(loader) // 5)   # log ~5 times per epoch
    t0 = time.time()

    for i, (src, tgt) in enumerate(loader):
        tgt_in  = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        logits, _ = model(src, tgt_in)
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()

        if i % log_every == 0:
            elapsed = time.time() - t0
            pct = 100 * (i + 1) / len(loader)
            print(f"    [{epoch}/{total_epochs}] step {i+1}/{len(loader)} "
                  f"({pct:.0f}%)  loss={loss.item():.4f}  "
                  f"elapsed={elapsed:.1f}s")

    return total_loss / len(loader)


def main():
    # ── Tokenizer ─────────────────────────────────────────────────────────
    corpus_file = "data/raw/all_corpus.txt"
    if not os.path.exists("tokenizer/indic_nmt.model"):
        print("Training tokenizer (one-time, uses 20k samples per pair)...")
        all_pairs = []
        for name, pair in PAIRS:
            all_pairs += load_pairs(name, pair, max_samples=20000)
        os.makedirs("data/raw", exist_ok=True)
        with open(corpus_file, "w", encoding="utf-8") as f:
            for s, t in all_pairs:
                f.write(s + "\n")
                f.write(t + "\n")
        train_tokenizer(corpus_file)
        print("Tokenizer trained.\n")

    tok = Tokenizer()

    # ── Dataset ───────────────────────────────────────────────────────────
    print("\nLoading training data...")
    all_pairs = []
    for name, pair in PAIRS:
        all_pairs += load_pairs(name, pair, max_samples=MAX_SAMPLES)

    if not all_pairs:
        print("No data loaded. Check your internet connection or dataset names.")
        return

    dataset = TranslationDataset(all_pairs, tok)
    loader  = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )
    print(f"\nTotal training samples: {len(dataset)}")
    print(f"Batches per epoch:      {len(loader)}")
    print(f"Device:                 {DEVICE}")

    # ── Model ─────────────────────────────────────────────────────────────
    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    model = Transformer(cfg).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters:       {n_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1, factor=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # ── Resume from checkpoint if available ───────────────────────────────
    best_loss   = float("inf")
    start_epoch = 1
    ckpt_path   = f"{CHECKPOINT_DIR}/best_model.pt"

    if os.path.exists(ckpt_path):
        print("Found existing checkpoint — resuming...")
        ckpt = torch.load(ckpt_path, map_location=DEVICE)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            best_loss   = ckpt.get("best_loss", float("inf"))
            start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resuming from epoch {start_epoch}, best loss so far: {best_loss:.4f}\n")

    if start_epoch > EPOCHS:
        print("Training already complete (all epochs done). "
              "Delete checkpoints/best_model.pt to retrain.\n")
        return

    # ── Training loop ─────────────────────────────────────────────────────
    print(f"Starting training: epochs {start_epoch}–{EPOCHS}\n")
    total_start = time.time()

    for epoch in range(start_epoch, EPOCHS + 1):
        print(f"── Epoch {epoch}/{EPOCHS} ──────────────────────────────────────")
        epoch_loss = train_epoch(model, loader, optimizer, criterion, epoch, EPOCHS)
        scheduler.step(epoch_loss)

        total_elapsed = time.time() - total_start
        print(f"  Epoch {epoch} done | avg loss={epoch_loss:.4f} | "
              f"total time={total_elapsed/60:.1f} min")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save({
                "epoch":      epoch,
                "model":      model.state_dict(),
                "optimizer":  optimizer.state_dict(),
                "best_loss":  best_loss,
                "vocab_size": tok.vocab_size,
            }, ckpt_path)
            print(f"  ✓ Checkpoint saved (best loss={best_loss:.4f})")
        print()

    total_time = time.time() - total_start
    print(f"Training complete. Best loss: {best_loss:.4f}")
    print(f"Total training time: {total_time/60:.1f} minutes")
    print(f"\nNext steps:")
    print(f"  python evaluate.py   — run BLEU scores")
    print(f"  python demo.py       — interactive side-by-side demo")
    print(f"  python visualize.py  — attention heatmaps")


if __name__ == "__main__":
    main()