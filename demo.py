from evaluate import load_custom_model, custom_greedy_decode, LANG_CODES

LANG_OPTIONS = {
    "1": "te",
    "2": "ta",
    "3": "hi",
}


def print_header():
    print("\n" + "=" * 62)
    print("        INDIC NMT — Translation Demo")
    print("        Custom Transformer  vs  Helsinki-NLP")
    print("=" * 62)
    print("\nLanguage pairs supported:")
    for k, code in LANG_OPTIONS.items():
        print(f"  {k}. English → {LANG_CODES[code]}")
    print("\nType 'quit' to exit, 'switch' to change language.\n")


def main():
    print("Loading custom model...")
    custom_model, tok = load_custom_model()
    print("Custom model loaded.\n")

    print_header()

    tgt_lang = "te"  # default
    print(f"Current target language: {LANG_CODES[tgt_lang]}")
    print("(Type 'switch' to change)\n")

    while True:
        try:
            src = input("Enter English text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if not src:
            continue

        if src.lower() == "quit":
            print("Bye!")
            break

        if src.lower() == "switch":
            print("\nSelect language:")
            for k, code in LANG_OPTIONS.items():
                print(f"  {k}. {LANG_CODES[code]}")
            choice = input("Choice (1/2/3): ").strip()
            if choice in LANG_OPTIONS:
                tgt_lang = LANG_OPTIONS[choice]
                print(f"Switched to: {LANG_CODES[tgt_lang]}\n")
            else:
                print("Invalid choice, keeping current language.\n")
            continue

        print()
        custom_out, _ = custom_greedy_decode(custom_model, tok, src, tgt_lang)

        col_w = 28
        print(f"  {'─'*58}")
        print(f"  {'SOURCE':<{col_w}}  {src}")
        print(f"  {'─'*58}")
        print(f"  {'Custom Transformer':<{col_w}}  {custom_out}")
        print(f"  {'─'*58}\n")


if __name__ == "__main__":
    main()