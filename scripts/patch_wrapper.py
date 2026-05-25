#!/usr/bin/env python3
# =========================================================================
#  patch_wrapper.py — aplica fixurile necesare pe wyoming_onnx_asr.py:
#   (1) declara 'ro' in lista de limbi (altfel modelul e gri in HA)
#   (2) pentru modele locale custom (cale absoluta), forteaza meta cu 'ro'
#       si incarca modelul ca tip 'nemo-conformer-ctc'
#
#  Idempotent: daca patch-ul e deja aplicat, nu strica nimic.
#  Usage: python patch_wrapper.py /cale/catre/wyoming_onnx_asr.py
# =========================================================================
import sys
import pathlib

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/app/wyoming_onnx_asr.py")
src = path.read_text()
changed = False

# --- Fix 1: adauga 'ro' in lista de limbi a modelului parakeet multilingv ----
old_langs = '"languages": ["en", "de", "es", "fr", "it", "nl", "ru"],'
new_langs = '"languages": ["ro", "en", "de", "es", "fr", "it", "nl", "ru"],'
if old_langs in src and new_langs not in src:
    src = src.replace(old_langs, new_langs)
    changed = True
    print("  [1] adaugat 'ro' in lista de limbi")

# --- Fix 2a: meta pentru model local custom (declara 'ro' catre HA) ----------
old_meta = '            meta = MODEL_REGISTRY.get(self.model_id, {"name": self.model_id})'
new_meta = '''            if self.model_id.startswith("/") or self.model_id.startswith("./"):
                meta = {
                    "name": "SpeD ParakeetRo (RO)",
                    "languages": ["ro"],
                    "attribution": "SpeeD UPB",
                    "description": "Model romanesc monolingv (CTC)",
                    "version": "1.0",
                }
            else:
                meta = MODEL_REGISTRY.get(self.model_id, {"name": self.model_id})'''
if old_meta in src and "SpeD ParakeetRo (RO)" not in src:
    src = src.replace(old_meta, new_meta)
    changed = True
    print("  [2a] meta cu 'ro' pentru model local custom")

# --- Fix 2b: incarca modelul local ca tip 'nemo-conformer-ctc' ---------------
old_load = '''        model = onnx_asr.load_model(
            model_id,
            providers=providers,
            sess_options=sess_options
        )'''
new_load = '''        if model_id.startswith("/") or model_id.startswith("./"):
            model = onnx_asr.load_model(
                "nemo-conformer-ctc",
                model_id,
                providers=providers,
                sess_options=sess_options
            )
        else:
            model = onnx_asr.load_model(
                model_id,
                providers=providers,
                sess_options=sess_options
            )'''
if old_load in src and '"nemo-conformer-ctc"' not in src:
    src = src.replace(old_load, new_load)
    changed = True
    print("  [2b] incarcare model local ca nemo-conformer-ctc")

if changed:
    path.write_text(src)
    print("Patch aplicat OK ->", path)
else:
    print("Nimic de patch-uit (deja aplicat sau structura diferita).")
    # Nu esuam: daca structura wrapperului upstream s-a schimbat, semnalam.
    if '"nemo-conformer-ctc"' not in src:
        print("ATENTIE: nu am gasit blocurile asteptate. Verifica manual wrapperul.")

