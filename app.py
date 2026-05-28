from flask import Flask, request, jsonify, send_from_directory
from evaluate import custom_greedy_decode, load_custom_model
from visualize import plot_attention
import os

app = Flask(__name__, static_folder="static")
model, tok = None, None

def load():
    global model, tok
    if model is None:
        model, tok = load_custom_model()

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/translate", methods=["POST"])
def translate():
    data = request.json
    text = data.get("text", "").strip()
    lang = data.get("lang", "te")
    if not text:
        return jsonify({"error": "No text provided"})
    load()
    translation, _ = custom_greedy_decode(model, tok, text, tgt_lang=lang)
    return jsonify({"translation": translation})

@app.route("/visualize", methods=["POST"])
def visualize():
    data = request.json
    text = data.get("text", "").strip()
    lang = data.get("lang", "te")
    if not text:
        return jsonify({"error": "No text provided"})
    load()
    translation, attn = custom_greedy_decode(model, tok, text, tgt_lang=lang)
    plot_attention(text, translation, attn, tok)
    return jsonify({"translation": translation, "heatmap": "/heatmap"})

@app.route("/heatmap")
def heatmap():
    return send_from_directory(".", "attention_heatmap.png")

@app.route("/speech", methods=["POST"])
def speech():
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided"})
    audio_file = request.files["audio"]
    lang = request.form.get("lang", "te")
    path = "temp_audio"
    audio_file.save(path)
    try:
        import whisper
        asr = whisper.load_model("tiny")
        result = asr.transcribe(path)
        src_text = result["text"].strip()
        load()
        translation, _ = custom_greedy_decode(model, tok, src_text, tgt_lang=lang)
        return jsonify({"transcribed": src_text, "translation": translation})
    except Exception as e:
        return jsonify({"error": str(e)})
    finally:
        if os.path.exists(path):
            os.remove(path)

if __name__ == "__main__":
    app.run(debug=False, port=7860)