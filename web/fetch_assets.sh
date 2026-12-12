#!/usr/bin/env bash
# Put the files the demo serves into public/ (they are not stored in git).
#
#   bash fetch_assets.sh [MODEL_FOLDER]
#
# Copies the reader from ../js and ONNX Runtime from ../node_modules (run `npm install` in the repository first),
# and takes the model files from MODEL_FOLDER, or downloads them from the Hugging Face repository when no folder
# is given. While the model repository is private, the token of the logged-in Hugging Face user is used.
# Punctuation, capitals and digits come from tittle (https://github.com/n4ze3m/tittle): its two JavaScript files
# and its model are downloaded too.
set -euo pipefail
cd "$(dirname "$0")"
ORT=../node_modules/onnxruntime-web/dist
BASE="https://huggingface.co/n4ze3m/tiny-eco/resolve/main"
TOKEN_FILE="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
TITTLE_CODE="https://raw.githubusercontent.com/n4ze3m/tittle/31472547dfecbf5640070e868cf4c8a7a459b3e2/web/public"
TITTLE_MODEL="https://huggingface.co/n4ze3m/tittle/resolve/main"
mkdir -p public/js public/vendor/ort public/assets public/tittle public/assets/tittle
for name in chunk.js dictation.mjs eco.js file_prefix.mjs head.mjs head_projection.mjs head_projection.wasm listhead.mjs live.js live_prefix.mjs mel.js word_context.mjs; do
  cp "../js/$name" "public/js/$name"
done
cp "$ORT/ort.wasm.min.mjs" "$ORT/ort-wasm-simd-threaded.mjs" "$ORT/ort-wasm-simd-threaded.wasm" public/vendor/ort/
for name in model.json tiny-eco.fp16.onnx head.bin words.tsv.gz context.bin; do
  if [ -n "${1:-}" ]; then
    cp "$1/$name" "public/assets/$name"
  elif [ -f "$TOKEN_FILE" ]; then
    curl -fsSL -H "Authorization: Bearer $(cat "$TOKEN_FILE")" -o "public/assets/$name" "$BASE/$name"
  else
    curl -fsSL -o "public/assets/$name" "$BASE/$name"
  fi
done
curl -fsSL -o public/tittle/tittle.js "$TITTLE_CODE/tittle.js"
curl -fsSL -o public/tittle/numbers.js "$TITTLE_CODE/numbers.js"
curl -fsSL -o public/assets/tittle/model.onnx "$TITTLE_MODEL/onnx/model.onnx"
curl -fsSL -o public/assets/tittle/pieces.txt "$TITTLE_MODEL/pieces.txt"
curl -fsSL -o public/assets/tittle/spellings.json "$TITTLE_MODEL/spellings.json"
ls -l public/assets public/assets/tittle public/vendor/ort
