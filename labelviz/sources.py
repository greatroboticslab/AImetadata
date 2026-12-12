"""Read files, folders, zips and tars without ever extracting anything to disk.

Everything the app opens is treated as untrusted: archives are read member by
member into memory, sizes are capped, and path tricks are harmless because no
member is ever written anywhere.
"""
from __future__ import annotations

import os
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Callable

MAX_MEMBER_BYTES = 200 * 1024 * 1024
MAX_ENTRIES = 300_000

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
SPLIT_WORDS = {
    "train": "train", "training": "train",
    "valid": "valid", "val": "valid", "validation": "valid",
    "test": "test", "testing": "test",
}


class SourceError(Exception):
    pass


@dataclass
class Entry:
    """One file inside whatever the user opened."""

    name: str  # posix path relative to the opened root
    root: str  # display name of what was opened
    size: int
    _read: Callable[..., bytes] = field(repr=False, default=lambda n, strict=True: b"")

    @property
    def basename(self) -> str:
        return self.name.rsplit("/", 1)[-1]

    @property
    def ext(self) -> str:
        return os.path.splitext(self.basename)[1].lower()

    @property
    def stem(self) -> str:
        return os.path.splitext(self.basename)[0]

    @property
    def parts(self) -> list[str]:
        return self.name.split("/")

    @property
    def label(self) -> str:
        return f"{self.root}:{self.name}" if self.name != self.basename or self.root != self.basename else self.name

    def read(self, limit: int = MAX_MEMBER_BYTES) -> bytes:
        if self.size > limit:
            raise SourceError(f"{self.name} is {self.size / 1e6:.0f} MB, over the {limit / 1e6:.0f} MB limit")
        data = self._read(limit)
        if len(data) > limit:
            raise SourceError(f"{self.name} is larger than the {limit / 1e6:.0f} MB limit")
        return data

    def head(self, n: int = 262144) -> bytes:
        """First n bytes only (enough for an image header)."""
        return self._read(n, False)

    def split_hint(self) -> str | None:
        for part in self.parts[:-1][::-1]:
            hit = SPLIT_WORDS.get(part.lower())
            if hit:
                return hit
        return None


class Collection:
    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.warnings: list[str] = []
        self._closers: list[Callable[[], None]] = []

    def close(self) -> None:
        for fn in self._closers:
            try:
                fn()
            except Exception:
                pass
        self._closers.clear()

    def add(self, entry: Entry) -> None:
        if len(self.entries) >= MAX_ENTRIES:
            if not any("too many files" in w for w in self.warnings):
                self.warnings.append(f"Stopped after {MAX_ENTRIES:,} files (too many files).")
            return
        self.entries.append(entry)


def _clean_member(name: str) -> str | None:
    name = name.replace("\\", "/").strip("/")
    if not name:
        return None
    parts = PurePosixPath(name).parts
    if any(p in ("..", ".") for p in parts):
        return None
    if parts[0] == "__MACOSX" or any(p.startswith("._") or p == ".DS_Store" for p in parts):
        return None
    return "/".join(parts)


def _read_capped(fh, limit: int, strict: bool = True) -> bytes:
    data = fh.read(limit + 1)
    if len(data) > limit:
        if strict:
            raise SourceError("file is larger than the size limit")
        data = data[:limit]
    return data


def _add_zip(col: Collection, path: Path, display: str) -> None:
    zf = zipfile.ZipFile(path)
    col._closers.append(zf.close)
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = _clean_member(info.filename)
        if name is None:
            continue

        def reader(limit, strict=True, _info=info):
            with zf.open(_info) as fh:
                return _read_capped(fh, limit, strict)

        col.add(Entry(name, display, info.file_size, reader))


def _add_tar(col: Collection, path: Path, display: str) -> None:
    tf = tarfile.open(path)
    col._closers.append(tf.close)
    for member in tf.getmembers():
        if not member.isfile():
            continue
        name = _clean_member(member.name)
        if name is None:
            continue

        def reader(limit, strict=True, _m=member):
            fh = tf.extractfile(_m)
            if fh is None:
                return b""
            with fh:
                return _read_capped(fh, limit, strict)

        col.add(Entry(name, display, member.size, reader))


def _add_folder(col: Collection, root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "__MACOSX")
        for fn in sorted(filenames):
            full = Path(dirpath) / fn
            if fn.startswith(".") or fn.startswith("~$") or full.is_symlink():
                continue
            rel = full.relative_to(root).as_posix()
            try:
                size = full.stat().st_size
            except OSError:
                continue

            def reader(limit, strict=True, _p=full):
                with open(_p, "rb") as fh:
                    return _read_capped(fh, limit, strict)

            col.add(Entry(rel, root.name or str(root), size, reader))


def open_paths(paths: list[str | os.PathLike]) -> Collection:
    """Open any mix of files, folders, zips and tars as one flat list of entries."""
    col = Collection()
    for raw in paths:
        p = Path(raw)
        if not p.exists():
            col.warnings.append(f"{p} does not exist.")
            continue
        try:
            if p.is_dir():
                _add_folder(col, p)
            elif zipfile.is_zipfile(p) and p.suffix.lower() not in (".xlsx", ".xlsm", ".xltx", ".docx"):
                _add_zip(col, p, p.name)
            elif p.suffix.lower() in (".tar", ".tgz", ".gz") and tarfile.is_tarfile(p):
                _add_tar(col, p, p.name)
            else:
                size = p.stat().st_size

                def reader(limit, strict=True, _p=p):
                    with open(_p, "rb") as fh:
                        return _read_capped(fh, limit, strict)

                col.add(Entry(p.name, p.name, size, reader))
        except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
            col.warnings.append(f"Could not open {p.name}: {exc}")
    # Common wrapper: one top-level folder holding everything (the way many zips are made).
    return col


def common_prefix(entries: list[Entry]) -> str:
    """Directory shared by all entries, so wrapper folders don't hide the train/valid/test split."""
    if not entries:
        return ""
    first = entries[0].parts[:-1]
    n = len(first)
    for e in entries[1:]:
        parts = e.parts[:-1]
        k = 0
        while k < min(n, len(parts)) and parts[k] == first[k]:
            k += 1
        n = k
        if n == 0:
            break
    return "/".join(first[:n])
