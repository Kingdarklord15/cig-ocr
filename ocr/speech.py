"""Offline text to speech for the command line (the web page uses the browser's own voices)."""


def _engine(rate):
    try:
        import pyttsx3
        engine = pyttsx3.init()
    except Exception as e:
        raise RuntimeError("No speech engine found. Run `pip install pyttsx3`; on Linux also "
                           "`sudo apt install espeak-ng`.") from e
    engine.setProperty("rate", rate)
    return engine


def speak(text, rate=165):
    engine = _engine(rate)
    engine.say(text)
    engine.runAndWait()


def save_audio(text, path, rate=165):
    engine = _engine(rate)
    engine.save_to_file(text, str(path))
    engine.runAndWait()
