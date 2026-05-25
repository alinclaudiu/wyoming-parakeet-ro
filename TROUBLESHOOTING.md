# Troubleshooting

Capcanele reale întâlnite la construirea acestui proiect și cum se rezolvă.
Le documentez ca să nu le mai descoperi de la zero.

## 1. `docker compose build` → `tls: unrecognized name`

Eroare la `registry-1.docker.io` la pull-ul imaginii de bază. **Nu e problemă de tag** —
e DNS/proxy pe host. Verifică:
```bash
cat /etc/docker/daemon.json     # vreun registry-mirror ciudat?
getent hosts registry-1.docker.io
curl -sI https://registry-1.docker.io/v2/
```
De obicei un DNS greșit sau un mirror de cache care prezintă cert nepotrivit.
Fix rapid: corectează DNS-ul / dezactivează mirror-ul și `systemctl restart docker`.

## 2. Modelul apare GRI în pipeline-ul HA (neselectabil)

HA filtrează motoarele STT după **limba anunțată** de server. Dacă serverul nu
declară `ro`, e gri când pipeline-ul e pe `ro_RO`. Două locuri în wrapper:

- Lista hardcodată de limbi per model (lipsea `ro`).
- `languages=meta.get("languages", ["en"])` — pentru un model local custom,
  `meta` nu conține `languages`, deci cădea pe `en`.

Fix: patch-ul din `scripts/patch_wrapper.py` forțează `ro` pentru modele locale.
**După patch, în HA: integrarea Wyoming → Reload** (altfel HA ține vechiul `describe`).

## 3. Confuzi câmpul STT cu Conversation agent

Un motor STT apare **doar** în dropdown-ul *Speech-to-text*, niciodată în
*Conversation agent*. Dacă „nu-l găsești în agent", e normal — caută în STT.

## 4. `ModelFileNotFoundError: File 'model.onnx' not found`

onnx-asr pentru `nemo-conformer-ctc` caută fișierul numit exact `model.onnx`.
Exportul NeMo poate produce `encoder-model.onnx`. Fix: salvează ca `model.onnx`
(scriptul de conversie corectat face deja asta).

## 5. `External data path does not exist: encoder-model.onnx.data`

Dacă redenumești `.onnx` dar nu și referința internă către fișierul `.data`,
graful nu-și mai găsește greutățile. Fie păstrezi numele pe care-l caută referința,
fie re-salvezi modelul cu `location` corect (scriptul corectat folosește
`model.onnx` + `model.onnx.data` coerent).

## 6. `ValueError: not enough values to unpack (expected 2, got 1)`

`vocab.txt` în format greșit. onnx-asr așteaptă fiecare linie ca `token id`
(token, spațiu, index), cu `▁` (U+2581) pentru spațiu inițial. Scriptul corectat
scrie exact acest format.

## 7. `AssertionError: encoder_out.shape[-1] <= self._vocab_size`

**Cea mai subtilă.** Modelul CTC scoate `len(labels)+1` clase (tokeni + blank CTC).
Dacă vocab-ul e indexat de la 1 (nu 0) sau îi lipsește blank-ul, numărul de clase
nu se potrivește → asertarea pică (și ai obține oricum text greșit).

Fix: vocab indexat de la **0**, cu **blank `<blk>` pe ultimul index**, total
exact câte clase scoate modelul. Verifică:
```bash
# cate clase scoate ONNX-ul (ultima dimensiune a output-ului 'logprobs')
python -c "import onnx; m=onnx.load('model.onnx', load_external_data=False); \
print([d.dim_value or d.dim_param for d in m.graph.output[0].type.tensor_type.shape.dim])"
# trebuie sa fie egal cu numarul de linii din vocab.txt
wc -l vocab.txt
```
Scriptul `convert_sped_ro.py` corectat produce vocab-ul corect din prima.

## 8. Gălăgie `pthread_setaffinity_np failed ... error code: 22`

Inofensivă — onnxruntime nu poate fixa thread-uri pe nuclee în container.
Setează `OMP_NUM_THREADS=4` (sau altă valoare) ca să dispară. Nu afectează
inferența pe GPU.

## 9. „No text recognized" în HA, deși testul izolat merge

Dacă modelul transcrie corect un `test.wav` dar HA zice „no text recognized",
problema e în pipeline (format audio / VAD), nu în model. Verifică logul
containerului în timp ce vorbești:
```bash
docker compose logs -f
```
Caută `PROCESSING | ...`, `EMPTY AUDIO SEGMENT`, `IGNORED SHORT AUDIO`. Dacă VAD-ul
taie prea agresiv, pornește cu `--no-vad` pentru test.

