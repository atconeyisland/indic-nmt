import torch
from sacrebleu.metrics import BLEU
from model import Transformer, Config
from tokenizer import Tokenizer

DEVICE = torch.device("cpu")
MAX_LEN = 64
LANG_CODES = {"te": "Telugu", "ta": "Tamil", "hi": "Hindi"}


def load_custom_model(checkpoint="checkpoints/best_model.pt"):
    tok = Tokenizer()
    cfg = Config()
    cfg.vocab_size = tok.vocab_size
    model = Transformer(cfg).to(DEVICE)
    ckpt = torch.load(checkpoint, map_location=DEVICE)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model, tok


def custom_greedy_decode(model, tok, src_text, tgt_lang="te", max_len=MAX_LEN):
    lang_token = f"<2{tgt_lang}>"
    src_ids = tok.encode(lang_token + " " + src_text)[:max_len]
    src_tensor = torch.tensor([src_ids], dtype=torch.long).to(DEVICE)
    tgt_ids = [tok.bos_id]
    attn_weights = None

    with torch.no_grad():
        for _ in range(max_len):
            tgt_tensor = torch.tensor([tgt_ids], dtype=torch.long).to(DEVICE)
            logits, attn = model(src_tensor, tgt_tensor)
            attn_weights = attn
            logits_step = logits[0, -1].clone()
            for prev_tok in set(tgt_ids[-8:]):
                logits_step[prev_tok] /= 2.0
            next_token = logits_step.argmax().item()
            if next_token == tok.eos_id:
                break
            tgt_ids.append(next_token)

    return tok.decode(tgt_ids[1:]), attn_weights


def evaluate(test_pairs, tgt_lang="te", checkpoint="checkpoints/best_model.pt"):
    print(f"\n{'='*60}")
    print(f"Evaluating: English → {LANG_CODES.get(tgt_lang, tgt_lang)}")
    print(f"{'='*60}")

    model, tok = load_custom_model(checkpoint)
    bleu = BLEU(effective_order=True)
    hyps, refs = [], []

    for src, ref in test_pairs:
        out, _ = custom_greedy_decode(model, tok, src, tgt_lang)
        hyps.append(out)
        refs.append(ref)
        print(f"\n  SRC:  {src}")
        print(f"  REF:  {ref}")
        print(f"  HYP:  {out}")

    score = bleu.corpus_score(hyps, [refs])
    print(f"\n{'─'*40}")
    print(f"  BLEU: {score.score:.2f}")
    print(f"  (10-20 expected for low-resource student model)")
    print(f"{'─'*40}")
    return score


if __name__ == "__main__":
    te_pairs = [
        ("I love you",            "నేను నిన్ను ప్రేమిస్తున్నాను"),
        ("How are you",           "మీరు ఎలా ఉన్నారు"),
        ("Good morning",          "శుభోదయం"),
        ("Thank you",             "ధన్యవాదాలు"),
        ("Where is the hospital", "ఆసుపత్రి ఎక్కడ ఉంది"),
    ]
    ta_pairs = [
        ("I love you",            "நான் உன்னை காதலிக்கிறேன்"),
        ("How are you",           "நீங்கள் எப்படி இருக்கிறீர்கள்"),
        ("Good morning",          "காலை வணக்கம்"),
        ("Thank you",             "நன்றி"),
        ("Where is the hospital", "மருத்துவமனை எங்கே உள்ளது"),
    ]
    hi_pairs = [
        ("I love you",            "मैं तुमसे प्यार करता हूँ"),
        ("How are you",           "आप कैसे हैं"),
        ("Good morning",          "सुप्रभात"),
        ("Thank you",             "धन्यवाद"),
        ("Where is the hospital", "अस्पताल कहाँ है"),
    ]

    evaluate(te_pairs, tgt_lang="te")
    evaluate(ta_pairs, tgt_lang="ta")
    evaluate(hi_pairs, tgt_lang="hi")