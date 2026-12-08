"""Read selected members of a large remote zip over HTTP range requests (no full download).

Used to fetch a few UA-DETRAC sequences from the 9.9 GB Zenodo archive. Members of one sequence are
stored next to each other, so each sequence is fetched as one contiguous byte range (in chunks, with
retries) and split into files locally.
"""
from __future__ import annotations

import io
import struct
import time
import zipfile
import zlib
from pathlib import Path

import requests

LOCAL_HEADER = struct.Struct("<4sHHHHHIIIHH")      # 30 bytes, signature b"PK\x03\x04"


def get_range(url: str, start: int, end: int, tries: int = 8, timeout: int = 300) -> bytes:
    """Bytes [start, end] (inclusive) of url; retries with backoff on errors or short reads."""
    for k in range(tries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout)
            if r.status_code == 206 and len(r.content) == end - start + 1:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(min(2 ** k, 60))
    raise IOError(f"range {start}-{end} of {url} failed after {tries} tries")


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile to read the directory)."""

    def __init__(self, url: str):
        h = requests.head(url, allow_redirects=True, timeout=60)
        h.raise_for_status()
        self.url = h.url
        self.size = int(h.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        data = get_range(self.url, self.pos, end)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(url: str) -> tuple[zipfile.ZipFile, str]:
    rf = RangeFile(url)
    return zipfile.ZipFile(io.BufferedReader(rf, buffer_size=1 << 20)), rf.url


def member_bytes(blob: bytes, base: int, info: zipfile.ZipInfo) -> bytes:
    """Decompress one member from a downloaded blob that starts at archive offset `base`."""
    off = info.header_offset - base
    sig, *_rest, n_name, n_extra = LOCAL_HEADER.unpack_from(blob, off)
    if sig != b"PK\x03\x04":
        raise ValueError(f"{info.filename}: bad local header")
    start = off + LOCAL_HEADER.size + n_name + n_extra
    raw = blob[start:start + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        return raw
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise ValueError(f"{info.filename}: unsupported compression {info.compress_type}")


def fetch_members(url: str, infos: list[zipfile.ZipInfo], all_infos: list[zipfile.ZipInfo],
                  out: dict[str, Path], chunk: int = 64 << 20) -> int:
    """Download the contiguous span holding `infos` and write each member to out[filename]."""
    infos = sorted(infos, key=lambda i: i.header_offset)
    offsets = sorted(i.header_offset for i in all_infos)
    first = infos[0].header_offset
    last = infos[-1]
    nxt = next((o for o in offsets if o > last.header_offset), None)
    end = (nxt - 1) if nxt is not None else (last.header_offset + 30 + len(last.filename) + 1024
                                             + last.compress_size)
    parts = [get_range(url, s, min(s + chunk, end + 1) - 1) for s in range(first, end + 1, chunk)]
    blob = b"".join(parts)
    for i in infos:
        p = out[i.filename]
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(member_bytes(blob, first, i))
        tmp.replace(p)
    return len(blob)
