# Training

The released weights were trained in three stages. Each stage reads the folder the one before it wrote.

| Stage | Script | Learns | Writes |
|---|---|---|---|
| 1 | `train_encoder.py` | the CTC encoder (9,787,616 parameters) | `last.pt`, `stats.json`, `bpe256.model` |
| 2 | `train_head.py` | the label-context head (139,392), then head and encoder together | `tiny-eco.pt`, `bpe256.model` |
| 3 | `train_attention.py` | local acoustic attention (20,494), with the head and the encoder | `tiny-eco.pt`, `bpe256.model` |
| | `export.py` | | `tiny-eco.onnx`, `head.bin`, `model.json` |

The word list and the word-context table are text data, not weights. The table is built by
[`../context/build_table.py`](../context/build_table.py).

```bash
pip install -e ".[train]"
```

## Fine-tune the released model

```bash
# 1. Features from Parquet files with a `text` column and an `audio` column (bytes).
#    Rows whose `split` column says "test" go to mine-test.
python train/prepare.py --parquet my_data/ --out feats --name mine

# 2. Train encoder, head and attention together from the released weights.
python train/train_attention.py --start tiny-eco --data feats --sets mine --out runs/mine --steps 1024

# 3. Make the files the reader loads, then read with them.
python train/export.py runs/mine --reader-from tiny-eco
node read.mjs talk.wav --model runs/mine --graph fp32
```

Text is lower-cased and stripped of marks; rows with digits or letters outside a-z are skipped. Mix in general
speech (`--sets mine:5 general`) if the model should stay good at everything else: `NAME:N` reads a set N times
per pass.

## The three stages from scratch

`prepare.py --stats` also writes `stats.json`, which a model trained from scratch needs.

**Stage 1.** The settings of the released encoder (1,350,000 updates):

```bash
python train/train_encoder.py --data feats --train SET [SET:K ...] --dev DEV --test TEST --out runs/encoder \
  --d 160 --layers 16 --factor 4 --kernel 15 --squeeze 4 12 --inter 12 --branch-scale 0.1 \
  --muon --lr 1e-3 --warmup 10000 --dropout 0 --time-masks 5 --batch-frames 120000 --steps 1350000 \
  --augment --augment-strength 0.4 --band-limit 0.3 --edges 1.0 --hard-cuts --join-clips \
  --kd 1.0 --kd-layers 8 16 --kd-taps 7 11 --mask-teacher-padding
```

`--kd` copies the features of a larger teacher model (Granite Speech) and needs them stored next to the
log-mel features (`NAME.t8.u8`, `NAME.t16.u8`, `teacher_pca.npz`). The script that stores them is not included;
leave `--kd` out to train without a teacher. `--hard-cuts` and `--join-clips` were used in the last part of the run.

**Stage 2.** First the head on the frozen encoder, then both together:

```bash
python train/train_head.py --start runs/encoder --data feats --sets SET [SET:K ...] --out runs/head --minutes 240
python train/train_head.py --start runs/head --data feats --sets SET [SET:K ...] --out runs/joint \
  --train-encoder 2e-5 --ctc-weight 0.3 --lr 3e-4 --cuts 0.5 --minutes 240
```

**Stage 3.**

```bash
python train/train_attention.py --start runs/joint --data feats --sets SET [SET:K ...] --out runs/final --steps 1024
python train/export.py runs/final --reader-from tiny-eco
```

`--reader-from` gives the reader's settings, the word list and the table; they fit any model with the same word
pieces. `export.py` writes the 32-bit graph only.

## What was checked, and what this is not

Checked on a CPU with a small set, a few steps per stage: every script runs, the stages chain from scratch and from
the released weights, and the result is read by `read.mjs`. Exporting the released `tiny-eco.pt` again gives the
released `head.bin` byte for byte and a graph with the same outputs as the released `tiny-eco.onnx`.

Not checked: a full training run from this folder. These scripts will not reproduce the released weights exactly:

- part of the training data is private, and the teacher features are not included;
- `train_encoder.py` and `train_head.py` are the scripts the weights were trained with, tidied up; the released run
  moved through several earlier versions of them;
- `train_attention.py` is the last stage's objective and schedule written for prepared sets. The released weights
  were trained with it on short windows cut from long recordings, and that cutting is not here.
