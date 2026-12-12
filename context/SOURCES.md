# What text is in the word-context table

The table (`context.bin`) is made from one 3-gram. This page records exactly which text went into that n-gram.
Nothing here is audio, and no private text is in it. The table is stored data, not learned weights.

## The three sources

| | Source | Licence | Lines | Words | In the mix |
|---|---|---|---|---|---|
| 1 | Training transcripts of LoquaciousSet (`speechbrain/LoquaciousSet`, file `loquacious_large_train.csv`) | CC BY 3.0 and CC BY 4.0 (the dataset card: "for research and commercial use") | 9,485,500 | 235,833,842 | once |
| 2 | Manual English captions of YODAS (`espnet/yodas`, text files of `en000` to `en005`, 2,898 files) | The videos were published by their uploaders under YouTube's Creative Commons licence (CC BY 3.0); the dataset repository is tagged CC BY 4.0 | 9,135,278 | 271,076,055 | once |
| 3 | Sentences written by a language model (Claude Haiku) around a list of recent words | Our own text | 53,407 | 883,563 | three times |

How each was prepared:

1. Lower-cased, everything but `a`–`z`, `'` and space removed, written in upper case, one utterance per line. Every
   line that shares a run of 8 words with a test reference (or equals one) was dropped: 2,377 lines. The references
   were the test sets in use at the time (AMI, Common Voice, LibriSpeech clean and other, URGENT 2024, VoxPopuli).
2. Captions joined per video into runs of about 30 words, same cleaning. Dropped: 14,153 runs that share 8 words
   with a test or development reference, and 415,101 duplicates. "Manual" means uploaded by the video's owner, not
   necessarily typed by a person.
3. Used as written.

The n-gram's vocabulary is 100,024 words: the most frequent words of sources 1 and 2 and the recent words of
source 3.

Build (KenLM):

    cat clean.txt yodas_clean.txt synth.txt synth.txt synth.txt |
      lmplz -o 3 --limit_vocab_file pub.vocab --prune 0 4 9 -S 5G -T /tmp --discount_fallback > ngram.arpa

509,560,583 words go in; 100,027 single words, 4,727,266 pairs and 4,816,476 triples come out.

## Checksums (SHA-256)

| File | Bytes | SHA-256 |
|---|---|---|
| `clean.txt` (source 1) | 1,277,274,777 | `5955f48d102db5160e40dd458efd4820faa4480305feb554b41344129c996230` |
| `yodas_clean.txt` (source 2) | 1,428,516,438 | `4f6f8c75fe9fb217c0ca8998ce29b5f618473375d8cde629a76ffd7fe739951f` |
| `synth.txt` (source 3) | 4,707,684 | `1125b285edd66b8ed3833b8f389a029084985a22db68d630cc651d6d84a67958` |
| `pub.vocab` | 837,355 | `a8f49e9b982a0a8d86c39327b72cea1e852d4aaab4769129ad4a432890a68fc5` |

The n-gram was rebuilt from these files with the command above, and the result was byte for byte the n-gram the
table was cut from.

## Overlap with the seven public test sets

The scores in the README are on seven public test sets. Source 1 was prepared before four of them were in use
(GigaSpeech, SPGISpeech, Earnings22, Monsoon), so the text was screened again against the references of all seven,
after the table was made. A line is counted when it shares a run of 8 words with a reference. No line was removed:
the table is the one that was measured.

| Source | Lines | Lines sharing a run | By set |
|---|---:|---:|---|
| 1 | 9,485,499 | 6,101 (0.064%) | SPGISpeech 4,386 · GigaSpeech 1,405 · AMI 244 · Monsoon 126 · Earnings22 34 |
| 2 | 9,135,278 | 0 | |
| 3 | 53,407 | 12 | GigaSpeech 9 · SPGISpeech 3 |

Seen from the test side, the shared runs are 1,891 of the 665,992 distinct 8-word runs of SPGISpeech (0.28%), 781
of 264,981 of GigaSpeech (0.29%), 39 of 38,498 of AMI, 32 of 33,937 of Monsoon, 18 of 15,429 of Earnings22, and
none of URGENT 2024 and VoxPopuli. Common phrases are counted too, so this is an upper bound on shared material.
The screen is `context/screen_sources.py`.

## From the n-gram to the table

`context/build_table.py` keeps the 65,534 most frequent n-gram words that are on the model's own word list
(`words.tsv.gz`), and of their 4,563,292 pairs and 4,614,818 triples the ones that add most per byte. No other text
enters. The shipped table was made with

    python build_table.py parse ngram.arpa words.tsv.gz pub-counts.json work
    python build_table.py count work clean.txt yodas_clean.txt synth.txt:3
    python build_table.py make work context.bin 10000000 --power 2

(`pub-counts.json` holds how often each n-gram word occurs in the text above; it only orders the words.)

and holds 62,784 words, 213,333 pairs with triples, 1,083,167 pairs without and 1,254,297 triples in 9,999,972
bytes (SHA-256 `0e7bd67eea6a8eeb0886e77468225a8dd86e8ee6cbd082d61f53ca18682b25bb`). The kept entries cover 90.6%
of the pair occurrences and 74.7% of the triple occurrences of the text. The same numbers are in the table's card
in `model.json`.
