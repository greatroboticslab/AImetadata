"""Turn the many spellings of an image name into one join key."""
from __future__ import annotations

import math
import os
import re

from .sources import IMAGE_EXTS

_RF_HASH = re.compile(r"\.rf\.[0-9a-fA-F]{8,}$")
_EXT_SUFFIX = re.compile(r"_(jpg|jpeg|png|bmp|tif|tiff|webp|gif)$", re.I)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value.is_integer():  # Excel turns 0012 or 12 into 12.0
            return str(int(value))
    return str(value).strip()


def image_key(value) -> str:
    """'train/IMG_0012_jpg.rf.9fa1c3.jpg', 'IMG 0012.JPG' and 'img-0012' all give 'img_0012'.

    Roboflow rewrites '.' to '_' and appends '.rf.<hash>' to every file name, so a
    spreadsheet that lists the original names still has to line up with the export.
    """
    s = _as_text(value).replace("\\", "/").rsplit("/", 1)[-1]
    stem, ext = os.path.splitext(s)
    if ext.lower() in IMAGE_EXTS:
        s = stem
    s = _RF_HASH.sub("", s)
    s = _EXT_SUFFIX.sub("", s)
    s = _NON_ALNUM.sub("_", s.lower()).strip("_")
    return s


def squash_key(key: str) -> str:
    """Looser fallback key: letters and digits only ('img_0012' == 'img0012')."""
    return _NON_ALNUM.sub("", key)


def looks_like_image_name(value) -> bool:
    s = _as_text(value)
    return bool(s) and os.path.splitext(s)[1].lower() in IMAGE_EXTS


def split_from_path(name: str) -> str | None:
    from .sources import SPLIT_WORDS

    for part in reversed(name.replace("\\", "/").split("/")[:-1]):
        hit = SPLIT_WORDS.get(part.lower())
        if hit:
            return hit
    return None


def normalize_split(value) -> str | None:
    from .sources import SPLIT_WORDS

    s = _as_text(value).lower()
    return SPLIT_WORDS.get(s)
