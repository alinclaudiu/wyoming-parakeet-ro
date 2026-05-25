#!/usr/bin/env bash
# =========================================================================
#  upload_to_hf.sh — urca modelul ONNX pre-convertit pe HuggingFace.
#  Rulezi O SINGURA DATA, dupa ce ai facut conversia local.
#
#  Necesita:
#   - un cont HuggingFace + token cu drept de WRITE (https://huggingface.co/settings/tokens)
#   - modelul deja convertit in ./models/sped-ro-onnx/ (4 fisiere)
#
#  Usage:
#   export HF_TOKEN="hf_xxxxxxxx"
#   ./upload_to_hf.sh AlinClaudiu/SpeD-ParakeetRo-110M-onnx
# =========================================================================
set -e

REPO_ID="${1:?Dă repo-ul ca argument, ex: AlinClaudiu/SpeD-ParakeetRo-110M-onnx}"
MODEL_DIR="${MODEL_DIR:-./models/sped-ro-onnx}"
CARD="$(dirname "$0")/../hf_release/README.md"

if [ -z "${HF_TOKEN:-}" ]; then
    echo "!! Setează HF_TOKEN (token cu drept de write):"
    echo "   export HF_TOKEN=hf_xxxxxxxx"
    exit 1
fi

for f in model.onnx model.onnx.data vocab.txt config.json; do
    if [ ! -f "${MODEL_DIR}/${f}" ]; then
        echo "!! Lipsește ${MODEL_DIR}/${f} — fă întâi conversia."
        exit 1
    fi
done

echo "==> Urc modelul în ${REPO_ID}"

docker run --rm \
  -e HF_TOKEN="${HF_TOKEN}" \
  -v "$(realpath "${MODEL_DIR}")":/model:ro \
  -v "$(realpath "${CARD}")":/model_card.md:ro \
  python:3.12-slim bash -lc "
    pip install -q huggingface_hub &&
    python -c \"
from huggingface_hub import HfApi
import os, shutil
api = HfApi(token=os.environ['HF_TOKEN'])
repo = '${REPO_ID}'
api.create_repo(repo, repo_type='model', exist_ok=True)
# copiem model card-ul ca README.md in folderul de upload
shutil.copy('/model_card.md', '/tmp/README.md')
api.upload_file(path_or_fileobj='/tmp/README.md', path_in_repo='README.md', repo_id=repo, repo_type='model')
for f in ['model.onnx','model.onnx.data','vocab.txt','config.json']:
    print('  urc', f)
    api.upload_file(path_or_fileobj=f'/model/{f}', path_in_repo=f, repo_id=repo, repo_type='model')
print('GATA -> https://huggingface.co/' + repo)
\""

