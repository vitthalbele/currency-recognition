import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_file
from werkzeug.utils import secure_filename
import cv2
from gtts import gTTS
import tempfile

# TensorFlow / Keras
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import img_to_array
    MODEL_AVAILABLE = True
except Exception:
    MODEL_AVAILABLE = False

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}

# ── Currency labels (Indian Rupees as example; swap for your dataset) ──────────
CURRENCY_LABELS = ["₹10", "₹20", "₹50", "₹100", "₹200", "₹500", "₹2000"]

IMG_SIZE = (224, 224)

# ── Load model if it exists ────────────────────────────────────────────────────
model = None
if MODEL_AVAILABLE:
    model_path = os.path.join("model", "currency_model.h5")
    if os.path.exists(model_path):
        model = load_model(model_path)
        print(f"[INFO] Model loaded from {model_path}")
    else:
        print("[WARN] No trained model found at model/currency_cnn.h5 — using demo mode")

# ── Helpers ────────────────────────────────────────────────────────────────────

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(file_bytes: bytes) -> np.ndarray:
    """Decode, resize, and normalise image for CNN inference.
    Uses PIL (same as Keras ImageDataGenerator) to avoid BGR/RGB mismatch."""
    from PIL import Image
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    img = img.resize(IMG_SIZE)                        # (224, 224)
    img = np.array(img, dtype="float32") / 255.0     # same rescale as training
    return np.expand_dims(img, axis=0)                # shape (1, 224, 224, 3)


def opencv_analysis(file_bytes: bytes) -> dict:
    """Return basic visual stats using OpenCV (color histogram, edge density)."""
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return {}

    # Dominant colour channel
    means = cv2.mean(img)[:3]          # B, G, R
    dominant = ["Blue", "Green", "Red"][int(np.argmax(means))]

    # Edge density (texture richness)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.count_nonzero(edges)) / edges.size

    return {
        "dominant_colour": dominant,
        "edge_density": round(edge_density, 4),
        "image_size": f"{img.shape[1]}×{img.shape[0]}",
    }


def predict(file_bytes: bytes) -> dict:
    """Run CNN prediction or fallback demo."""
    analysis = opencv_analysis(file_bytes)

    if model is not None:
        tensor = preprocess_image(file_bytes)
        preds = model.predict(tensor)[0]
        idx = int(np.argmax(preds))
        confidence = float(preds[idx])
        label = CURRENCY_LABELS[idx] if idx < len(CURRENCY_LABELS) else "Unknown"
        return {
            "denomination": label,
            "confidence": round(confidence * 100, 2),
            "all_scores": {
                lbl: round(float(p) * 100, 2)
                for lbl, p in zip(CURRENCY_LABELS, preds)
            },
            "opencv": analysis,
            "demo_mode": False,
        }

    # ── Demo mode (no trained model) ──────────────────────────────────────────
    # Map dominant colour heuristic to a denomination for demonstration
    colour_map = {"Blue": "₹100", "Green": "₹500", "Red": "₹2000"}
    demo_label = colour_map.get(analysis.get("dominant_colour", ""), "₹50")
    demo_conf = round(65 + analysis.get("edge_density", 0) * 100, 2)
    demo_conf = min(demo_conf, 95.0)

    return {
        "denomination": demo_label,
        "confidence": demo_conf,
        "all_scores": {lbl: round(100 / len(CURRENCY_LABELS), 2) for lbl in CURRENCY_LABELS},
        "opencv": analysis,
        "demo_mode": True,
    }


def generate_audio(text: str) -> str:
    """Generate TTS audio and return base64-encoded MP3."""
    tts = gTTS(text=text, lang="en", slow=False)
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tts.save(tmp.name)
        tmp_path = tmp.name
    with open(tmp_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")
    os.unlink(tmp_path)
    return audio_b64


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict_route():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "" or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    file_bytes = file.read()
    try:
        result = predict(file_bytes)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    # Generate audio feedback
    demo_note = " (Demo mode — train the model for accurate results)" if result["demo_mode"] else ""
    speech_text = (
        f"This is a {result['denomination']} note "
        f"with {result['confidence']} percent confidence.{demo_note}"
    )
    try:
        result["audio_b64"] = generate_audio(speech_text)
    except Exception:
        result["audio_b64"] = None   # gTTS may fail offline

    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
