#!/usr/bin/env python3
# =========================================================================
#  convert_sped_ro.py
#  Exportă modelul românesc SpeD ParakeetRo (hibrid TDT-CTC, .nemo)
#  în format ONNX pe ramura CTC — singura cale care merge curat în onnx-asr.
#
#  Rezultat: un folder cu encoder ONNX + vocab + config, exact ce așteaptă
#  onnx-asr pentru un model de tip "nemo-conformer-ctc".
# =========================================================================
import json
import shutil
from pathlib import Path

import onnx
from onnx.external_data_helper import convert_model_to_external_data
import nemo.collections.asr as nemo_asr

# --- Configurare -------------------------------------------------------
# Numele modelului pe HuggingFace. Verifică-l: poate fi gabrielpirlo/...
# sau alt repo. Dacă ai deja fișierul .nemo local, pune calea către el.
MODEL_SOURCE = "gabrielpirlo/SpeD_ParakeetRo_110M_TDT-CTC"
OUT_DIR = Path("/out/sped-ro-onnx")   # folderul final, montat ca volum
# -----------------------------------------------------------------------

print(f"[1/6] Încarc modelul: {MODEL_SOURCE}")
# from_pretrained acceptă fie un nume HF, fie o cale către un .nemo local
if MODEL_SOURCE.endswith(".nemo"):
    model = nemo_asr.models.ASRModel.restore_from(MODEL_SOURCE)
else:
    model = nemo_asr.models.ASRModel.from_pretrained(MODEL_SOURCE)

model.eval()

# --- CRUCIAL: comutăm modelul pe decoderul CTC înainte de export -------
# Modelul e hibrid TDT+CTC. Exportul TDT e problematic; CTC merge curat.
print("[2/6] Comut pe decoderul CTC (hybrid -> ctc)")
try:
    model.change_decoding_strategy(decoder_type="ctc")
except Exception as e:
    print(f"   ! change_decoding_strategy a dat: {e}")
    print("   continui — set_export_config va forța decoder_type=ctc")

# Spune-i exportorului explicit să folosească ramura CTC
model.set_export_config({"decoder_type": "ctc"})

# Local attention — ajută la stabilitate pe audio mai lung
print("[3/6] Activez local attention (rel_pos_local_attn)")
try:
    model.change_attention_model("rel_pos_local_attn", [128, 128])
except Exception as e:
    print(f"   ! change_attention_model a dat (ignorabil): {e}")

# --- Export propriu-zis ------------------------------------------------
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)
temp_dir = OUT_DIR / "temp"
temp_dir.mkdir(parents=True, exist_ok=True)

print("[4/6] Export ONNX (poate dura câteva minute)")
# Pe un model CTC, NeMo salvează un singur graf encoder+ctc.
model.export(str(temp_dir / "model.onnx"))

# NeMo poate produce 'encoder-model.onnx' (split) sau 'model.onnx' (unit).
# Tratăm ambele cazuri.
produced = list(temp_dir.glob("*.onnx"))
print(f"   fișiere ONNX produse: {[p.name for p in produced]}")

# Alegem fișierul encoder/principal
enc = None
for cand in ["encoder-model.onnx", "model.onnx"]:
    if (temp_dir / cand).exists():
        enc = temp_dir / cand
        break
if enc is None and produced:
    enc = produced[0]
if enc is None:
    raise SystemExit("Nu am găsit niciun fișier .onnx exportat — verifică logul de mai sus.")

# Salvăm sub numele pe care onnx-asr îl caută pentru CTC: model.onnx
# Greutățile mari merg într-un fișier extern .data, cu referința corectă.
print("[5/6] Repacchetez ONNX cu external data (model.onnx)")
onnx_model = onnx.load(str(enc))
final_enc = OUT_DIR / "model.onnx"
data_name = "model.onnx.data"
convert_model_to_external_data(
    onnx_model,
    all_tensors_to_one_file=True,
    location=data_name,
    size_threshold=1024,
)
onnx.save(onnx_model, str(final_enc))

# --- Vocab / tokens ----------------------------------------------------
# onnx-asr (familia nemo-conformer-ctc) așteaptă vocab.txt în format "token id",
# indexat de la 0, cu blank-ul CTC pe ULTIMUL index.
# CRUCIAL: modelul CTC scoate len(labels)+1 clase (tokeni + blank). Vocab-ul
# trebuie să aibă exact atâtea linii, altfel pică `encoder_out.shape <= vocab_size`.
print("[6/6] Scriu vocab.txt + config.json")
labels = None
# Capul CTC al modelului hibrid expune vocabularul ordonat de la index 0.
for attr in ("ctc_decoder", "decoder"):
    obj = getattr(model, attr, None)
    if obj is not None and hasattr(obj, "vocabulary"):
        labels = list(obj.vocabulary)
        print(f"   vocab din model.{attr}.vocabulary ({len(labels)} tokeni)")
        break
if labels is None:
    # fallback: tokenizer, ordonat după id (presupune 0-indexat)
    v = model.tokenizer.tokenizer.get_vocab()
    labels = [t for t, _ in sorted(v.items(), key=lambda kv: kv[1])]
    print(f"   vocab din tokenizer.get_vocab() ({len(labels)} tokeni)")

with open(OUT_DIR / "vocab.txt", "w", encoding="utf-8") as f:
    for i, tok in enumerate(labels):
        f.write(f"{tok} {i}\n")
    f.write(f"<blk> {len(labels)}\n")   # blank CTC pe ultimul index
print(f"   total scris: {len(labels) + 1} linii (tokeni + blank)")

# Un config minimal — îl ajustăm dacă onnx-asr cere câmpuri în plus
config = {
    "model_type": "nemo-conformer-ctc",
    "languages": ["ro"],
    "sample_rate": 16000,
}
with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

# Curățăm temp
shutil.rmtree(temp_dir, ignore_errors=True)

print("\n✅ GATA. Conținut final în", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print("   -", p.name, f"({p.stat().st_size/1e6:.1f} MB)")
print("\nPasul următor: copiază folderul în ./models/ și încarcă-l cu onnx-asr.")

