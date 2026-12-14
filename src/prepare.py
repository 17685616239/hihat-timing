"""Rebuild causal windows from the unmodified public GMD MIDI archive."""

import csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
import mido

ROOT = Path(__file__).resolve().parents[1]


def extract(ride=False):
    pitches = (51, 53, 59) if ride else (22, 26, 42, 44, 46)
    prefix = "ride_" if ride else ""
    archive = ROOT / "data/groove.zip"
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == "651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e"
    ), "Unexpected GMD archive"
    hist = []
    meta = []
    counts = [0] * 5
    with zipfile.ZipFile(archive) as z:
        for r in csv.DictReader(io.TextIOWrapper(z.open("groove/info.csv"))):
            counts[0] += 1
            if r["beat_type"] != "beat" or r["time_signature"] != "4-4":
                continue
            counts[1] += 1
            t = 0.0
            hits = []
            for e in mido.MidiFile(
                file=io.BytesIO(z.read("groove/" + r["midi_filename"]))
            ):
                t += 1000 * e.time
                if e.type == "note_on" and e.velocity > 0 and e.note in pitches:
                    counts[2] += 1
                    if not hits or t - hits[-1] >= 40:
                        hits.append(t)
            counts[3] += len(hits)
            if len(hits) < 18:
                continue
            counts[4] += 1
            delta = np.diff(hits)
            w = np.lib.stride_tricks.sliding_window_view(delta, 17)
            hist.append(w)
            meta.extend(
                (int(r["drummer"][7:]), r["id"], i + 17, hits[i + 16])
                for i in range(len(w))
            )
    X = np.vstack(hist)
    d, track, idx, time = map(np.asarray, zip(*meta))
    print(
        "tracks, eligible, raw attacks, kept attacks, useful tracks",
        counts,
        "windows",
        len(X),
    )
    np.savez_compressed(
        ROOT / ("data/" + prefix + "windows.npz"),
        x=X[:, :16],
        y=X[:, 16],
        drummer=d,
        track=track,
        idx=idx,
        time=time,
    )
    with (ROOT / ("data/" + prefix + "source_counts.txt")).open("w") as f:
        print(counts, len(X), file=f)


if __name__ == "__main__":
    extract()
