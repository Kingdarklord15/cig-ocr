# Image to text to speech

Give it a photo or scan of printed English and it reads whole sentences, then speaks them aloud.

It grew out of a CRNN trained on 6-character codes (the notebook in this repo). The same network
was fine-tuned on full lines of text, starting from the original weights.

## Run it

```bash
pip install -r requirements.txt
python app.py                       # then open http://127.0.0.1:5000
```

Choose, drop or paste an image, then press **Listen**. The sentence being spoken is highlighted;
tap any sentence to start from there. You can edit the text before listening.

From the command line:

```bash
python read_image.py photo.jpg                      # print the text
python read_image.py photo.jpg --speak              # read it aloud
python read_image.py photo.jpg --audio speech.wav   # save the speech
```

On Linux, command line speech also needs `sudo apt install espeak-ng`.

To open the web app on a phone on the same Wi-Fi, run `python app.py --host 0.0.0.0` and visit
`http://<computer's IP>:5000`. This is Flask's development server, so don't expose it to the internet.

## How it works

1. `ocr/layout.py` straightens the page, finds the lines and works out reading order, including columns.
2. `ocr/model.py` is the CRNN (CNN, BiLSTM, CTC). It now knows 98 characters, including spaces,
   lowercase, punctuation and ₹ € £, and accepts lines of any length.
3. `ocr/reader.py` reads each line and joins them back into sentences and paragraphs.
4. Speech uses the browser's voices in the web app and `pyttsx3` on the command line.

## Accuracy

Character error rate on 1,000 generated lines, using fonts and text kept out of training:

| Lines | Error rate |
|---|---|
| Clean | 0.21% |
| Blurred, noisy, tilted or low resolution | 0.84% |

These are synthetic lines. Expect more mistakes on real photos.

**Known limits:** printed English only. Handwriting, Hindi and accented letters are not supported, street signs
in busy photos are unreliable, and icons beside text can add stray characters.

## Train it further

Put plain text files in `corpus/` (the NLTK Brown, Gutenberg, Webtext and Inaugural corpora were used), then:

```bash
pip install fonttools
python training/train_lines.py --corpus corpus --resume weights/crnn_lines.pth --minutes 60
```

Training uses the fonts installed on a Linux machine, on the CPU. The included weights took 45 minutes on 2 cores.

## Tests

```bash
pip install pytest
python -m pytest
```
