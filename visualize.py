import torch
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # headless safe
from evaluate import load_custom_model, custom_greedy_decode

def plot_attention(src_text, checkpoint="checkpoints/best_model.pt"):
    model, tok = load_custom_model(checkpoint)
    src_tokens = tok.encode(src_text)
    src_labels = [tok.sp.id_to_piece(i) for i in src_tokens]

    translation, attn_weights = custom_greedy_decode(model, tok, src_text)

    if attn_weights is None:
        print("No attention weights captured.")
        return

    # attn_weights: (B, heads, tgt_len, src_len)
    attn = attn_weights[0].mean(0).cpu().detach().numpy()  # avg over heads
    tgt_len, src_len = attn.shape
    attn = attn[:, :len(src_labels)]

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(attn, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(src_labels)))
    ax.set_xticklabels(src_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Decoder steps")
    ax.set_xlabel("Source tokens")
    ax.set_title(f'Attention: "{src_text}" → "{translation}"')
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig("attention_heatmap.png", dpi=150)
    print(f"Saved to attention_heatmap.png")
    print(f"Translation: {translation}")

if __name__ == "__main__":
    plot_attention("How are you doing today")