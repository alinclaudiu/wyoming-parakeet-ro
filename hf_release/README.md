---
language:
- ro
license: apache-2.0
library_name: onnx
tags:
- automatic-speech-recognition
- speech
- onnx
- onnx-asr
- nemo
- parakeet
- fastconformer
- ctc
- romanian
- ro
base_model: gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC
pipeline_tag: automatic-speech-recognition
---

# SpeD ParakeetRo 110M — ONNX (CTC) pentru onnx-asr / Wyoming

Acesta este modelul [gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC](https://huggingface.co/gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC)
**exportat în ONNX pe ramura CTC**, gata de încărcat cu
[onnx-asr](https://github.com/istupakov/onnx-asr) ca `nemo-conformer-ctc`.

Scopul: STT **românesc monolingv** pentru pipeline-uri de voce Home Assistant
(prin Wyoming), fără confuzia de limbă a modelelor multilingve și fără a mai
necesita NeMo / PyTorch pe mașina de inferență.

## Conținut

| Fișier | Descriere |
|---|---|
| `model.onnx` | graful encoder + cap CTC |
| `model.onnx.data` | greutățile (external data) |
| `vocab.txt` | vocabular `token id`, indexat de la 0, cu blank CTC la final |
| `config.json` | configurare minimală pentru onnx-asr |

## Utilizare

```python
import onnx_asr, soundfile as sf
m = onnx_asr.load_model("nemo-conformer-ctc", "cale/catre/folder")
w, sr = sf.read("test.wav", dtype="float32")
print(m.recognize(w, sample_rate=sr))
```

Sau direct cu serverul Wyoming pentru Home Assistant:
[wyoming-parakeet-ro](https://github.com/alinclaudiu/wyoming-parakeet-ro).

## Cum a fost convertit

Exportat din `.nemo` cu NeMo (`decoder_type=ctc`), apoi repacchetat ca
`model.onnx` + external data, cu `vocab.txt` în formatul cerut de onnx-asr
(token+id de la 0, blank pe ultimul index = numărul de clase al modelului).
Scriptul complet: vezi repo-ul GitHub de mai sus.

## Note

- Decodare **CTC greedy** — latență mică, ideal pentru comenzi de voce.
  Pentru acuratețe maximă (TDT + beam + KenLM) folosește modelul original cu NeMo.
- Audio: 16 kHz mono.

## Atribuire & licență

- Model original: **SpeD ParakeetRo 110M**, SpeeD @ POLITEHNICA București,
  Apache-2.0. Lucrare: [arXiv:2511.03361](https://arxiv.org/abs/2511.03361).
- Model de bază: NVIDIA `parakeet-tdt_ctc-110m` (CC-BY-4.0).

Acest export păstrează licența Apache-2.0 a modelului original. Nu sunt afiliat
cu autorii; mulțumiri pentru munca lor.

