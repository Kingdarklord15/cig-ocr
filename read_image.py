"""Read the text in an image, and optionally speak it.

    python read_image.py photo.jpg
    python read_image.py photo.jpg --speak
    python read_image.py photo.jpg --audio speech.wav
"""
import argparse
import sys

from ocr import OCRReader
from ocr.speech import save_audio, speak


def main():
    ap = argparse.ArgumentParser(description="Image to text to speech")
    ap.add_argument("image")
    ap.add_argument("--speak", action="store_true", help="read the text aloud")
    ap.add_argument("--audio", metavar="FILE", help="save the speech to an audio file")
    ap.add_argument("--rate", type=int, default=165, help="words per minute")
    ap.add_argument("--lines", action="store_true", help="show each line with its confidence")
    a = ap.parse_args()
    result = OCRReader().read(a.image)
    if not result.text:
        sys.exit("No text found.")
    if a.lines:
        for l in result.lines:
            print(f"{l.confidence:4.0%}  {l.text}")
    else:
        print(result.text)
    try:
        if a.audio:
            save_audio(result.text, a.audio, a.rate)
        if a.speak:
            speak(result.text, a.rate)
    except RuntimeError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
