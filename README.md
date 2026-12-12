# tiny-eco

tiny-eco is a small English speech recognizer. It has 9.9M parameters and runs on one CPU thread, in Node or in a
browser. It reads files and writes live captions.

[Demo](https://tiny-eco.n4ze3m.com) · [Weights](https://huggingface.co/n4ze3m/tiny-eco)

## Features

- **Small.** 9,947,502 parameters, 31.7 MB with everything it needs.
- **CPU only.** One thread, through ONNX Runtime.
- **Live captions.** Updates every 400 ms; a word is final 1.2 seconds after it was spoken.
- **11.37% word error rate** on seven public test sets.

## Install

```bash
git clone https://github.com/n4ze3m/tiny-eco
cd tiny-eco
npm install
hf download n4ze3m/tiny-eco --local-dir tiny-eco
```

## Usage

```bash
node read.mjs talk.wav
```

Audio must be a 16 kHz mono WAV file: `ffmpeg -i talk.mp3 -ac 1 -ar 16000 talk.wav`

| Option | Meaning |
|---|---|
| `--live` | Write what live captions would write. |
| `--no-context` | Read without the word-context table. |
| `--model DIR` | The model folder. Default `tiny-eco`. |

From JavaScript:

```js
import * as ort from "onnxruntime-web";
import { open } from "./js/tiny-eco.mjs";

const eco = await open("tiny-eco", ort);
console.log(await eco.transcribe(wave));   // Float32Array, 16 kHz mono
await eco.close();
```

## Scores

Word error rate (%) on seven public English test sets, with the Open ASR Leaderboard's scorer.

| | Mean | AMI | Earnings22 | GigaSpeech | SPGISpeech | URGENT 2024 | Monsoon | VoxPopuli |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tiny-eco | **11.37** | 12.15 | 13.72 | 11.45 | 5.23 | 21.87 | 10.46 | 4.69 |
| Without the word-context table | 11.86 | 12.58 | 14.63 | 11.85 | 5.55 | 22.46 | 11.11 | 4.86 |

The word list and the word-context table are stored data, not learned weights. These sets were read many times
during development, so they are not unseen.

## How it works

![The encoder, the label-context head and the reader](docs/method.svg)

- **Encoder.** A 16-layer Conformer with a CTC layer scores 256 word pieces for every 40 ms of audio.
- **Label-context head.** A small head adds a correction to those scores, using the last two word pieces
  already written. The encoder still runs only once. I call this Logit-Residual Label-Context CTC.
- **Reader.** A prefix search picks the text, helped by a word list and a word-context table (which words tend
  to follow which).

Details: [spec/READER.md](spec/READER.md), [context/FORMAT.md](context/FORMAT.md) and
[context/SOURCES.md](context/SOURCES.md).

## Model files

| File | Size | Contents |
|---|---:|---|
| `tiny-eco.fp16.onnx` | 20.1 MB | Encoder, 16-bit weights. The default. |
| `tiny-eco.onnx` | 39.7 MB | Encoder, 32-bit weights. |
| `tiny-eco.int8.onnx` | 14.6 MB | Encoder, 8-bit weights. Slightly less accurate. |
| `head.bin` | 0.56 MB | Label-context head. |
| `words.tsv.gz` | 0.98 MB | Word list. |
| `context.bin` | 10.0 MB | Word-context table. |
| `model.json` | | Word pieces and reader settings. |
| `tiny-eco.pt`, `bpe256.model` | 40.4 MB | PyTorch weights and word-piece model. |

## Web demo

`web/` is the page at [tiny-eco.n4ze3m.com](https://tiny-eco.n4ze3m.com). It runs the model in the browser, from a
file, the microphone or a browser tab. [tittle](https://github.com/n4ze3m/tittle) adds the punctuation, capitals
and digits.

```bash
bash web/fetch_assets.sh
python3 -m http.server -d web/public
```

## PyTorch

`src/tiny_eco` defines the model and loads `tiny-eco.pt`.

```bash
pip install -e ".[check]"
python -m tiny_eco.reference tiny-eco    # compares PyTorch with the ONNX graph
```

## Training

[`train/`](train/README.md) has the three training stages (encoder, label-context head, local attention), a
fine-tuning recipe that starts from the released weights, and the export to the files the reader loads. The
word-context table is built by [`context/build_table.py`](context/build_table.py).

```bash
pip install -e ".[train]"
python train/prepare.py --parquet my_data/ --out feats --name mine
python train/train_attention.py --start tiny-eco --data feats --sets mine --out runs/mine --steps 1024
python train/export.py runs/mine --reader-from tiny-eco
```

## Tests

```bash
npm run check
```

## Training data

LibriSpeech, Common Voice, People's Speech, VoxPopuli, YODAS and AMI (through LoquaciousSet), Earnings-22, and a
private dataset I created, which may be open-sourced in the near future if it is OK to do so.

## Limits

- English only, 16 kHz mono input.
- Output is lower-case words: no punctuation, capital letters or digits.
- Strong accents, noise and new names are harder.
- Live captions run about 1.2 seconds behind the speaker.

## Credits

- [ibm-granite/granite-speech-5.0-470m-turboctc](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
  and [Reson8/Rumble-2-Flash](https://huggingface.co/Reson8/Rumble-2-Flash) helped label and train. Neither is
  needed to run the model.
- Claude Haiku wrote the synthetic sentences used in the word-context table.
- Datasets: AMI (CC BY 4.0), YODAS (CC BY 3.0), LibriSpeech (CC BY 4.0), People's Speech (CC BY and CC BY-SA),
  Earnings-22 (CC BY-SA 4.0), LoquaciousSet (CC BY 3.0 and CC BY 4.0).

## License

Apache-2.0 for the code and the weights.
