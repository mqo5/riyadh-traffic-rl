"""The range-request fetcher decodes members from a downloaded byte span exactly like zipfile."""
from __future__ import annotations

import zipfile

from src.vision.remote_zip import member_bytes


def test_member_bytes_from_a_span(tmp_path):
    p = tmp_path / "a.zip"
    data = {"x/img00001.jpg": b"\xff\xd8" + bytes(range(256)) * 20, "x/img00002.txt": b"0 0.5 0.5 0.1 0.1\n" * 50}
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("first.bin", b"skip me" * 100, compress_type=zipfile.ZIP_STORED)
        z.writestr("x/img00001.jpg", data["x/img00001.jpg"], compress_type=zipfile.ZIP_STORED)
        z.writestr("x/img00002.txt", data["x/img00002.txt"], compress_type=zipfile.ZIP_DEFLATED)
    raw = p.read_bytes()
    infos = [i for i in zipfile.ZipFile(p).infolist() if i.filename.startswith("x/")]
    base = infos[0].header_offset
    span = raw[base:]                                  # what fetch_members downloads for these members
    for i in infos:
        assert member_bytes(span, base, i) == data[i.filename]
