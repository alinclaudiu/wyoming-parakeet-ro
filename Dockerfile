# =========================================================================
#  Wyoming ParakeetRo — STT romanesc monolingv pentru Home Assistant
#  Imagine subtire (onnxruntime-gpu), wrapper patch-uit la build.
#  Modelul se descarca + converteste la primul start (first_run.sh).
# =========================================================================
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    OMP_NUM_THREADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip git ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv

WORKDIR /app

# Wrapperul Wyoming + onnx-asr (upstream)
RUN git clone --depth 1 https://github.com/chiabre/wyoming-onnx-asr.git .

# Runtime ASR cu GPU + utilitare pentru conversie/descarcare
RUN pip install --upgrade pip \
    && pip install "onnx-asr[gpu,hub]" wyoming "onnx>=1.16" huggingface_hub \
    && if [ -f requirements-gpu.txt ]; then pip install -r requirements-gpu.txt; fi

# Patch-ul nostru: declara 'ro' catre HA + accepta modele locale custom
COPY scripts/patch_wrapper.py /app/scripts/patch_wrapper.py
RUN python /app/scripts/patch_wrapper.py /app/wyoming_onnx_asr.py

# Scripturi de first-run + conversie
COPY scripts/convert_sped_ro.py /app/scripts/convert_sped_ro.py
COPY scripts/first_run.sh /app/scripts/first_run.sh
RUN chmod +x /app/scripts/first_run.sh

ENV MODEL="/models/sped-ro-onnx" \
    MODEL_DIR="/models" \
    URI="tcp://0.0.0.0:10300" \
    ONNX_REPO="AlinClaudiu/SpeD-ParakeetRo-110M-onnx"

EXPOSE 10300
VOLUME ["/models"]

# first_run.sh: daca modelul ONNX nu exista, il descarca + converteste,
# apoi porneste serverul Wyoming.
ENTRYPOINT ["/app/scripts/first_run.sh"]

