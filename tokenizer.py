import sentencepiece as spm
import os

LANGUAGES = ["en", "te", "hi", "ta"]
PAIRS = [("te", "en"), ("hi", "te"), ("ta", "en")]

def train_tokenizer(input_file, model_prefix="tokenizer/indic_nmt", vocab_size=32000):
    os.makedirs("tokenizer", exist_ok=True)
    spm.SentencePieceTrainer.train(
        input=input_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=0.9999,
        model_type="bpe",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
        user_defined_symbols="<2te>,<2ta>,<2hi>,<2en>",
        input_sentence_size=2000000,
        shuffle_input_sentence=True
    )
    print("Tokenizer saved to tokenizer/")


class Tokenizer:
    def __init__(self, model_path="tokenizer/indic_nmt.model"):
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)
        self.pad_id = self.sp.piece_to_id("<pad>")
        self.bos_id = self.sp.piece_to_id("<s>")
        self.eos_id = self.sp.piece_to_id("</s>")

    def encode(self, text, add_special=True):
        ids = self.sp.encode(text, out_type=int)
        if add_special:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids):
        ids = [i for i in ids if i not in (self.bos_id, self.eos_id, self.pad_id)]
        return self.sp.decode(ids)

    def batch_encode(self, texts, max_len=128):
        encoded = [self.encode(t) for t in texts]
        padded = [e[:max_len] + [self.pad_id] * max(0, max_len - len(e)) for e in encoded]
        import torch
        return torch.tensor(padded, dtype=torch.long)

    @property
    def vocab_size(self):
        return self.sp.get_piece_size()