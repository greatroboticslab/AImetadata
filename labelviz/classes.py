"""Read structure out of class names by grammar, not by a fixed list of objects.

Laser Labeler class names follow a pattern:

    las_<event>                              las_first-incidence
    obj_<object>_<material>_<color>_<incid>  obj_pen_rubber_red_first
    component1 / component2                  merged scheme
    <any of the above>__component1           components scheme

Anything else is kept as-is (family "other"), so ordinary Roboflow class names
like "cat" or "stop-sign" pass straight through.
"""
from __future__ import annotations

import re

COMPONENT = re.compile(r"^(?P<base>.*?)(?:__)?(?P<comp>component\s*\d+)$", re.I)


def decode_class(name: str) -> dict:
    out = {
        "family": "other", "object": None, "material": None,
        "color": None, "incidence": None, "event": None, "component": None,
    }
    if not isinstance(name, str) or not name:
        return out
    s = name.strip()

    m = COMPONENT.match(s)
    if m:
        out["component"] = re.sub(r"\s+", "", m.group("comp").lower())
        s = m.group("base")
        if not s:
            out["family"] = "component"
            return out

    low = s.lower()
    if low.startswith("las_"):
        out["family"] = "laser"
        out["event"] = low[4:].replace("-", " ").replace("_", " ").strip() or None
    elif low.startswith("obj_"):
        out["family"] = "object"
        parts = low[4:].split("_")
        out["object"] = parts[0].replace("-", " ") or None
        if len(parts) > 1:
            out["material"] = parts[1].replace("-", " ") or None
        if len(parts) > 2:
            out["color"] = parts[2].replace("-", " ") or None
        if len(parts) > 3:
            out["incidence"] = "_".join(parts[3:]).replace("-", " ") or None
    return out


def decode_all(names) -> dict[str, dict]:
    return {n: decode_class(n) for n in names}


def pretty(name: str, max_len: int = 28) -> str:
    """Short label for chart axes."""
    s = str(name)
    return s if len(s) <= max_len else s[: max_len - 1] + "…"
