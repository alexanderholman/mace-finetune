"""Evaluate a fine-tuned MACE .model file on the held-out test set.

Same fields as foundation_eval_all.json, so the fine-tuned model can be
compared directly with the frozen-foundation baseline:
  test baseline (MACE-MP-0 small): mean |dE|/atom 0.167 eV,
  mean dE/atom -0.167 eV, mean force MAE 0.278 eV/A (n=54).

Usage:
  python eval_finetuned.py <model.model> [output.json]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from ase.io import read
from mace.calculators import MACECalculator

base = Path("/home/hatch/workspace/mace-test")
model_path = sys.argv[1]
out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else base / "finetune" / "finetuned_eval_test.json"

test = read(str(base / "dataset_clean" / "test.xyz"), index=":")
print(f"test frames: {len(test)}  model: {model_path}", flush=True)
calc = MACECalculator(model_paths=[model_path], device="cpu", default_dtype="float64")
results = []
for atoms in test:
    dft_e = float(atoms.get_potential_energy())
    dft_f = np.asarray(atoms.get_forces())
    atoms.calc = calc
    t1 = time.time()
    mp_e = float(atoms.get_potential_energy())
    mp_f = np.asarray(atoms.get_forces())
    dt = time.time() - t1
    results.append({
        "rel": atoms.info.get("outcar", ""),
        "natoms": len(atoms),
        "dft_e_per_atom": dft_e / len(atoms),
        "mace_e_per_atom": mp_e / len(atoms),
        "de_per_atom": (mp_e - dft_e) / len(atoms),
        "force_mae": float(np.abs(mp_f - dft_f).mean()),
        "force_maxerr": float(np.abs(mp_f - dft_f).max()),
        "seconds": float(dt),
    })
    print(f"{len(results)}/{len(test)} {len(atoms)} atoms "
          f"dE/atom={(mp_e - dft_e) / len(atoms):+.3f} "
          f"F-MAE={np.abs(mp_f - dft_f).mean():.3f} {dt:.1f}s", flush=True)

json.dump(results, open(out_path, "w"), indent=1)
de = np.array([r["de_per_atom"] for r in results])
fm = np.array([r["force_mae"] for r in results])
print(f"FINETUNED TEST n={len(results)} mean|dE|/atom={np.abs(de).mean():.3f} eV "
      f"mean dE/atom={de.mean():+.3f}  mean F-MAE={fm.mean():.3f} eV/A")
print(f"BASELINE      TEST n=54  mean|dE|/atom=0.167 eV "
      f"mean dE/atom=-0.167  mean F-MAE=0.278 eV/A")
print("wrote", out_path)
