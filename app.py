"""Web app: choose a photo, get the text, listen to it.  Run: python app.py"""
import argparse
import threading

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge

from ocr import OCRReader

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
reader = OCRReader()
lock = threading.Lock()


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/read")
def read():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Choose an image first."), 400
    try:
        image = Image.open(file.stream)
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify(error="That file isn't an image this app can open. Try a JPG or PNG."), 400
    with lock:
        result = reader.read(image)
    return jsonify(text=result.text, confidence=round(result.confidence, 3), lines=len(result.lines))


@app.errorhandler(RequestEntityTooLarge)
def too_large(_):
    return jsonify(error="That image is over 20 MB. Try a smaller one."), 413


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to open it from a phone on the same Wi-Fi")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    app.run(host=a.host, port=a.port)
