"""Download only the public GMD MIDI archive and verify it before use."""

from urllib.request import urlopen
from pathlib import Path
import hashlib

URL = "https://storage.googleapis.com/magentadata/datasets/groove/groove-v1.0.0-midionly.zip"
SHA = "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"


def ensure_data():
    dst = Path(__file__).resolve().parent / "data/groove.zip"
    dst.parent.mkdir(exist_ok=True)
    if dst.exists():
        payload = dst.read_bytes()
    else:
        with urlopen(URL, timeout=90) as r:
            payload = r.read()
    if hashlib.sha256(payload).hexdigest() != SHA:
        raise ValueError(
            "Archive checksum mismatch. Check the source and data/groove.zip."
        )
    if not dst.exists():
        dst.write_bytes(payload)
    print("Verified GMD v1.0.0 MIDI archive", flush=True)


if __name__ == "__main__":
    ensure_data()
