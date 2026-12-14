"""Rebuild every data product in-place, starting with the original MIDI zip."""

from pathlib import Path
import subprocess, sys, argparse
from src.prepare import extract
from fetch_data import ensure_data

ROOT = Path(__file__).resolve().parent


def call(*args):
    subprocess.run([sys.executable, *args], check=True, cwd=ROOT)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    ensure_data()
    extract()
    extract(True)
    call("run.py", "--jobs", str(a.jobs))
    for name in ["analysis", "robustness", "transfer", "figures", "verify"]:
        call(name + ".py")
