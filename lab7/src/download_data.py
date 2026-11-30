"""Download the NLBSE'23 issue dataset into lab7/data/raw/.

The archives are unpacked while they stream in, so no .tar.gz is kept. The
server cannot resume a download: if it drops, run this again. A file is only
given its final name once its row count matches the published size. Only the
standard library is needed.
"""

import csv
import io
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://tickettagger.blob.core.windows.net/datasets/"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PUBLISHED_ROWS = {"train": 1_275_881, "test": 142_320}

csv.field_size_limit(10**9)


class ForwardOnly(io.RawIOBase):
    """Lets TextIOWrapper read a tar member from a non-seekable stream."""

    def __init__(self, source):
        self.source = source

    def readable(self):
        return True

    def readinto(self, buffer):
        chunk = self.source.read(len(buffer))
        buffer[:len(chunk)] = chunk
        return len(chunk)


def stream_rows(name):
    """Yield the header, then each row, of the CSV inside a remote .tar.gz."""
    url = f"{BASE_URL}nlbse23-issue-classification-{name}.csv.tar.gz"
    with urllib.request.urlopen(url, timeout=120) as response:
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                base = member.name.rsplit("/", 1)[-1]
                if member.isfile() and base.endswith(".csv") and not base.startswith("._"):
                    raw = io.BufferedReader(ForwardOnly(archive.extractfile(member)))
                    text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline="")
                    yield from csv.reader(text)
                    return
    raise RuntimeError(f"no CSV found in {url}")


def download(name):
    target = RAW_DIR / f"{name}.csv"
    if target.exists():
        print(f"{target.name} already present, skipping")
        return

    partial = target.with_suffix(".part")
    started = time.time()
    count = 0
    rows = stream_rows(name)

    with open(partial, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(next(rows))
        for row in rows:
            writer.writerow(row)
            count += 1
            if count % 100_000 == 0:
                print(f"{name}: {count} rows, {time.time() - started:.0f}s", flush=True)

    if count != PUBLISHED_ROWS[name]:
        raise RuntimeError(f"{name}: got {count} rows, expected {PUBLISHED_ROWS[name]}")

    partial.rename(target)
    print(f"{name}: done, {count} rows in {time.time() - started:.0f}s", flush=True)


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for part in sys.argv[1:] or ["train", "test"]:
        download(part)
