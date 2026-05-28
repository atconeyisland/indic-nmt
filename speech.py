import whisper
from evaluate import load_custom_model, custom_greedy_decode

def speech_to_translation(audio_path, tgt_lang="te", checkpoint="checkpoints/best_model.pt"):
    print("Loading speech model...")
    asr = whisper.load_model("tiny")

    print("Transcribing audio...")
    result = asr.transcribe(audio_path)
    src_text = result["text"].strip()
    print(f"Transcribed: {src_text}")

    print("Translating...")
    model, tok = load_custom_model(checkpoint)
    translation, _ = custom_greedy_decode(model, tok, src_text, tgt_lang)
    print(f"Translation ({tgt_lang}): {translation}")
    return src_text, translation

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python speech.py <audio_file.wav> [te/ta/hi]")
        print("Example: python speech.py hello.wav te")
    else:
        lang = sys.argv[2] if len(sys.argv) > 2 else "te"
        speech_to_translation(sys.argv[1], tgt_lang=lang)