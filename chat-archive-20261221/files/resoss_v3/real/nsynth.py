"""Reproduce the official NSynth prefixes. Only reads data unless --fetch is passed."""
from pathlib import Path
import argparse
import hashlib
import io
import re
import tarfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "cache"
BASE = "https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth/"
# split, local name, start, length in bytes, SHA-256
PARTS = [
    ("train", "train.part", 0, 140000000, "a8a1213c2dc00fb807f832fe17c599106f05a6e0b48d95f0acaed27305647932"),
    ("test", "test.part", 0, 50000000, "ca189f9b0cfe14da20a16d16c427760dc017c3a2cf04b8fb22881c3cf56763da"),
    ("test", "test2.part", 50000000, 100000000, "d092b3774735cc57cb89ca5c39b8635ee2305e0a45a587aa018ab377e1d62f45"),
]
FS, N, START, HISTORY, FUTURE = 16000, 1024, 4, 12, 8


def check(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == digest


def fetch():
    import subprocess
    CACHE.mkdir(exist_ok=True)
    for split, name, start, size, digest in PARTS:
        path = CACHE / name
        if check(path, size, digest):
            continue
        if path.exists():
            raise ValueError(f"Existing file does not match expected SHA256: {path}")
        url = BASE + f"nsynth-{split}.jsonwav.tar.gz"
        subprocess.run(["curl", "--fail", "--range", f"{start}-{start+size-1}",
                        "--max-filesize", str(size), "--max-time", "300",
                        "--output", str(path), url], check=True)
        if not check(path, size, digest):
            raise ValueError(f"SHA256 mismatch: {path}")


class ChainedReader:
    """Supply the test byte ranges as one contiguous tar stream."""
    def __init__(self, paths):
        self.paths = iter(paths)
        self.fp = None

    def read(self, n):
        out = bytearray()
        while len(out) < n:
            if self.fp is None:
                p = next(self.paths, None)
                if p is None:
                    break
                self.fp = p.open("rb")
            chunk = self.fp.read(n - len(out))
            if not chunk:
                self.fp.close()
                self.fp = None
            out.extend(chunk)
        return bytes(out)

    def close(self):
        if self.fp:
            self.fp.close()


def project(x, pitch):
    """Select using history only. Return disjoint rectangular DFT coordinates."""
    frames = x.reshape(-1, N)
    h = frames[:HISTORY]
    rms = np.sqrt(np.mean(h*h))
    f = 440 * 2**((pitch - 69)/12) * np.array([1., 2.])
    bins = np.rint(N*f/FS).astype(int)
    assert 0 < bins[0] < bins[1] < N//2
    z = (2/N) * np.fft.rfft(frames, axis=1)[:, bins]
    if rms <= 1e-12 or np.any(np.sqrt(np.mean(abs(z[:HISTORY])**2, 0)) < .05*rms):
        return None
    z *= np.exp(-2j*np.pi*np.arange(len(z))[:, None]*N*f/FS)
    return z / np.where(abs(z) > 0, abs(z), 1.)


def load(split):
    paths = []
    for subset, name, offset, size, digest in PARTS:
        if subset == split:
            p = CACHE / name
            if not check(p, size, digest):
                raise ValueError(f"Run python nsynth.py --fetch first. Missing or corrupt: {p}")
            paths.append(p)
    src = ChainedReader(paths)
    counts = {"full_wav": 0, "acoustic": 0, "in_range": 0}
    ids, notes, us = [], [], []
    try:
        with tarfile.open(fileobj=src, mode="r|gz") as archive:
            for rec in archive:
                if not rec.isfile() or not rec.name.endswith(".wav"):
                    continue
                raw = archive.extractfile(rec).read()
                counts["full_wav"] += 1
                m = re.fullmatch(r"nsynth-" + split + r"/audio/([a-z]+_acoustic_[0-9]+)-([0-9]+)-[0-9]+\.wav", rec.name)
                if not m:
                    continue
                counts["acoustic"] += 1
                inst, pitch = m[1], int(m[2])
                if not 40 <= pitch <= 84:
                    continue
                counts["in_range"] += 1
                with wave.open(io.BytesIO(raw), "rb") as w:
                    assert w.getparams()[:4] == (1, 2, FS, 4*FS)
                    w.setpos(N*START)
                    x = np.frombuffer(w.readframes(N*(HISTORY+FUTURE)), "<i2").astype(float)/32768
                z = project(x, pitch)
                if z is not None:
                    ids.append(inst)
                    notes.append(Path(rec.name).stem)
                    us.append(z)
    except tarfile.ReadError as e:
        # The last member is intentionally incomplete. Hash verified above.
        if "unexpected end of data" not in str(e):
            raise
    finally:
        src.close()
    assert len(notes) == len(set(notes))
    counts.update(usable=len(ids), instruments=len(set(ids)))
    return np.array(us), np.array(ids), notes, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fetch", action="store_true", help="Download up to 290 MB of official NSynth prefixes")
    args = p.parse_args()
    if args.fetch:
        fetch()
    train, test = load("train"), load("test")
    print("Train/test", train[-1], test[-1])
    assert not set(train[1]).intersection(test[1])
