"""Where data, run outputs and trained models live.

Override with environment variables if your data are elsewhere (e.g. on a cluster):
    ZEUS21_NPE_DATA   training sets written by mkdata_zeus21.py   (default: <repo>/data)
    ZEUS21_NPE_RUNS   training / inference outputs                (default: <repo>/runs)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("ZEUS21_NPE_DATA", ROOT / "data"))
RUNS = Path(os.environ.get("ZEUS21_NPE_RUNS", ROOT / "runs"))
MODELS = ROOT / "models"  # final trained models shipped with the repo

FINAL_CKPTS = [MODELS / f"npe_zeus21_v1_z9_k800_n10000_bright9_seed{s}.pt" for s in (42, 43, 44)]
COUNT_EMULATOR = MODELS / "count_emulator_z9.pt"
