#!/usr/bin/env bash
# =========================================================================
#  first_run.sh — pull & run curat.
#  Daca modelul ONNX lipseste, il DESCARCA din repo-ul HF cu ONNX-ul
#  pre-convertit (fara NeMo, fara conversie). Apoi porneste serverul Wyoming.
# =========================================================================
set -e

MODEL_PATH="${MODEL:-/models/sped-ro-onnx}"
# Repo HF cu ONNX-ul gata convertit (seteaza-l in compose: ONNX_REPO)
ONNX_REPO="${ONNX_REPO:-AlinClaudiu/SpeD-ParakeetRo-110M-onnx}"

if [ ! -f "${MODEL_PATH}/model.onnx" ]; then
    # Daca repo-ul HF n-a fost inca setat (placeholder), instruim clar.
    if echo "${ONNX_REPO}" | grep -q "USERNAME"; then
        echo "!! ONNX_REPO nu e setat (inca pe placeholder: ${ONNX_REPO})."
        echo "   1) Publica modelul ONNX: ./scripts/upload_to_hf.sh USER/REPO"
        echo "   2) Seteaza ONNX_REPO in docker-compose.yml cu repo-ul real."
        echo "   3) Reporneste: docker compose up -d"
        exit 1
    fi
    echo "==> Model ONNX absent. Il descarc din ${ONNX_REPO} (o singura data)..."
    mkdir -p "${MODEL_PATH}"
    python -c "
from huggingface_hub import snapshot_download
import os
snapshot_download(
    '${ONNX_REPO}',
    repo_type='model',
    local_dir='${MODEL_PATH}',
    allow_patterns=['model.onnx','model.onnx.data','vocab.txt','config.json'],
)
print('Model descarcat in ${MODEL_PATH}')
"
fi

# Verificare finala
if [ ! -f "${MODEL_PATH}/model.onnx" ]; then
    echo "!! Descarcarea a esuat. Verifica ONNX_REPO si conexiunea la HuggingFace."
    exit 1
fi

echo "==> Model gasit: ${MODEL_PATH}/model.onnx"
echo "==> Pornesc serverul Wyoming pe ${URI}"

exec python /app/wyoming_onnx_asr.py \
    --uri "${URI}" \
    --model "${MODEL}" \
    --model-dir "${MODEL_DIR}"

