"""Download single C3D files from the OpenBiomechanics release zips.

The C3D files left the OpenBiomechanics git tree; they are now only in the zip
assets of the GitHub release `dataset-v1` (hitting 432 MB, pitching 185 MB).
This reads the zip's index and the wanted members with HTTP range requests, so
the whole zip is not downloaded. zipfile checks each member's CRC-32.

Usage:
    python core/obp_c3d.py 000009_000123_63_140_R_001_746.c3d [more names]

Data: The OpenBiomechanics Project (Driveline Baseball), CC BY-NC-SA 4.0.
"""

import argparse
import io
import re
import urllib.request
import zipfile

from paths import RAW_DIR

RELEASE = ("https://github.com/drivelineresearch/openbiomechanics/releases/"
           "download/dataset-v1/{mode}_c3d.zip")

# USER_SESSION_HEIGHT_WEIGHT_PITCHNUMBER_PITCHTYPE_SPEED / ..._SIDE_SWINGNUMBER_SPEED
TRIAL = {
    "pitching": re.compile(r"\d+_\d+_\d+_\d+_\d+_[A-Z]{2}_\d+\.c3d"),
    "hitting": re.compile(r"\d+_\d+_\d+_\d+_[LRS]_\d+_\d+\.c3d"),
}


# The trials used when a script is run without --input (formerly the committed
# copies pitching_sample.c3d / hitting_sample.c3d; same bytes).
SAMPLE = {
    "pitching": "000002_003034_73_207_002_FF_809.c3d",
    "hitting": "000004_000103_75_236_R_003_972.c3d",
}


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests."""

    def __init__(self, url):
        self.pos = 0
        req = urllib.request.Request(url, method="HEAD",
                                     headers={"User-Agent": "baseball-cv"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            self.url = resp.url  # after the redirect to the storage host
            self.size = int(resp.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = offset + {io.SEEK_SET: 0, io.SEEK_CUR: self.pos,
                             io.SEEK_END: self.size}[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size or not len(buf):
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={
            "User-Agent": "baseball-cv", "Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            if resp.status != 206:
                raise RuntimeError(f"server ignored the range request ({resp.status})")
            data = resp.read()
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def mode_of(name):
    """'pitching' or 'hitting' from a trial file name (None for static models)."""
    return next((m for m, rx in TRIAL.items() if rx.fullmatch(name)), None)


def open_release(mode):
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(RELEASE.format(mode=mode)),
                                             buffer_size=1 << 20))


def trial_members(zf, mode):
    """{file name: zip member} of the trials (no static models), sorted by path."""
    out = {}
    for member in sorted(zf.namelist()):
        name = member.rsplit("/", 1)[-1]
        if TRIAL[mode].fullmatch(name):
            out[name] = member
    return out


def save(zf, member, dest):
    """Write one member; the file appears only when it is complete."""
    part = dest.with_suffix(".part")
    part.write_bytes(zf.read(member))
    part.replace(dest)


def fetch(names, raw_dir=RAW_DIR):
    """Make sure the named trials are in raw_dir; return their paths."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = {}
    for name in names:
        mode = mode_of(name)
        if mode is None:
            raise ValueError(f"not a trial file name: {name}")
        if (raw_dir / name).exists():
            print(f"  Already exists: {name}")
        else:
            missing.setdefault(mode, []).append(name)
    for mode, wanted in missing.items():
        with open_release(mode) as zf:
            members = trial_members(zf, mode)
            for name in wanted:
                if name not in members:
                    raise FileNotFoundError(f"{name} is not in {mode}_c3d.zip")
                save(zf, members[name], raw_dir / name)
                print(f"  Downloaded: {name}")
    return [raw_dir / name for name in names]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download OBP C3D trials by name")
    parser.add_argument("names", nargs="+")
    fetch(parser.parse_args().names)
