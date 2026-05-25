# Wyoming ParakeetRo 🇷🇴

Server **Wyoming** (Home Assistant) pentru **STT românesc monolingv**, accelerat GPU,
pe baza modelului [SpeD ParakeetRo 110M](https://huggingface.co/gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC)
(FastConformer hibrid TDT-CTC, fine-tuned pe română de echipa SpeeD, POLITEHNICA București).

## De ce există

Modelele multilingve (Parakeet v3, Whisper) confundă des româna cu italiana,
spaniola sau franceza — mai ales pe comenzi scurte de voce. Acest proiect rulează
un model **monolingv românesc**: nu *poate* confunda limba, fiindcă știe doar română.
Rezultat: transcriere mai consistentă și mai rapidă pentru pipeline-urile de voce HA.

Pe scurt: container subțire (doar `onnxruntime`, fără PyTorch), model exportat pe
ramura **CTC** (decodare greedy rapidă), montat ca volum și ușor de actualizat.

## Quick start (Docker Compose)

```bash
git clone https://github.com/alinclaudiu/wyoming-parakeet-ro.git
cd wyoming-parakeet-ro
docker compose up -d
docker compose logs -f
```

La prima pornire, modelul se descarcă de la HuggingFace și se convertește automat
în ONNX (durează câteva minute, o singură dată — rezultatul rămâne în volumul `./models`).
Caută în log `Server ready (GPU=True)`.

## Integrare Home Assistant

Settings → Devices & Services → **Add Integration** → **Wyoming Protocol**
→ Host: IP-ul serverului · Port: `10300`.

Apoi alege `parakeet-ro` ca motor **Speech-to-text** în pipeline-ul tău de voce
(asigură-te că limba pipeline-ului e **Română**).

## Cerințe

- Docker + **NVIDIA Container Toolkit** (pentru GPU)
- Driver NVIDIA 550+ și o placă cu suport CUDA 12.6 (testat pe RTX 3090)
- ~2 GB VRAM (modelul e mic, 110M parametri)
- CPU-only e posibil (setează `--cpu`), dar mai lent

## Configurare

Variabile de mediu (în `docker-compose.yml`):

| Variabilă | Implicit | Descriere |
|---|---|---|
| `MODEL` | `/models/sped-ro-onnx` | Calea către modelul ONNX local |
| `MODEL_DIR` | `/models` | Directorul de modele |
| `URI` | `tcp://0.0.0.0:10300` | Adresa serverului Wyoming |
| `OMP_NUM_THREADS` | `4` | Reduce gălăgia onnxruntime din log |

Placa GPU se alege în `docker-compose.yml` la `device_ids`.

## Cum funcționează (pe scurt)

1. La build, imaginea ia wrapperul [chiabre/wyoming-onnx-asr](https://github.com/chiabre/wyoming-onnx-asr)
   și aplică un patch mic (declară limba `ro` către HA + acceptă modele locale custom).
2. La primul start, `scripts/first_run.sh` descarcă `.nemo`-ul românesc și-l
   convertește în ONNX pe ramura CTC (vezi `scripts/convert_sped_ro.py`).
3. `onnx-asr` încarcă modelul ca `nemo-conformer-ctc` și servește prin Wyoming.

## Note de performanță

Modelul rulează pe **CTC greedy** — ideal pentru comenzi de voce (latență mică).
Pentru acuratețe maximă pe dictare lungă, modelul de bază suportă și TDT + beam +
KenLM, dar asta cere un server NeMo nativ (mai greu). Pentru HA, CTC greedy e
mai mult decât suficient.

## Troubleshooting

Vezi [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — documentează capcanele reale
întâlnite la construirea acestui proiect (model gri în HA, nepotriviri de vocab,
external data ONNX etc.).

## Atribuire & licență

- **Model:** [SpeD ParakeetRo 110M](https://huggingface.co/gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC)
  de SpeeD @ POLITEHNICA București — licență Apache-2.0.
  Lucrare: [arXiv:2511.03361](https://arxiv.org/abs/2511.03361).
- **Model de bază:** [NVIDIA parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) — CC-BY-4.0.
- **Wrapper Wyoming:** [chiabre/wyoming-onnx-asr](https://github.com/chiabre/wyoming-onnx-asr).
- **Runtime ASR:** [istupakov/onnx-asr](https://github.com/istupakov/onnx-asr).

Acest proiect: licență Apache-2.0 (vezi [LICENSE](LICENSE)). Nu sunt afiliat cu
echipele de mai sus; mulțumiri pentru munca lor open-source.

