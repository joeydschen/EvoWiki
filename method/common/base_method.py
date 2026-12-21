# -*- coding: utf-8 -*-
"""Base class + shared utilities for all methods.

Every method implements:
    class XxxMethod(BaseMethod):
        name = "xxx"
        def answer(self, record, model_key) -> dict

`answer` returns:
    {"prediction": str, "usage": {...}|None, "extra": {...}}

The runner handles dataset iteration, resume, concurrency and scoring, so a
method only needs to map ONE record -> ONE prediction. This guarantees that
every (dataset, method, model) triple runs in isolation.
"""
import re

# ============================================================
# Context-unit splitting (for memory / wiki incremental methods)
# ============================================================
_MEETING_MARK = re.compile(r"={3,}\s*(?:Meeting|第\s*\d+\s*场|会议)[^\n=]*={0,}", re.I)


def split_context_units(record: dict) -> list:
    """Split a record's context into ordered units (meetings / chat sessions /
    documents) for incremental processing.

    Returns a list of {"idx": int, "title": str, "text": str}.
    Falls back to a single unit when no structure markers are found.
    """
    ctx = record.get("context", "") or ""
    kind = record.get("context_kind", "")

    if not ctx.strip():
        return []

    # 1) explicit meeting markers ("===== Meeting N =====" or
    #    "===== Meeting N (2025-06-15) =====" with an injected blueprint date)
    parts = _split_on_marker(ctx, r"={3,}\s*Meeting\s*\d+[^\n=]*={3,}")
    if len(parts) > 1:
        return _wrap_units(parts)

    # 1b) dated chat-session markers ("===== Session N (date) =====")
    parts = _split_on_marker(ctx, r"={3,}\s*Session\s*\d+[^\n=]*={3,}")
    if len(parts) > 1:
        return _wrap_units(parts)

    # 2) chinese meeting markers
    parts = _split_on_marker(ctx, r"={3,}\s*第\s*\d+\s*场[^\n=]*={0,}")
    if len(parts) > 1:
        return _wrap_units(parts)

    # 3) chat sessions ("role: content" lines) -> group every blank-line block
    if kind == "chat_sessions":
        blocks = [b for b in re.split(r"\n{2,}", ctx) if b.strip()]
        if len(blocks) > 1:
            return [{"idx": i + 1, "title": f"session_{i+1}", "text": b}
                    for i, b in enumerate(blocks)]

    # 4) documents separated by blank lines
    if kind == "documents":
        blocks = [b for b in re.split(r"\n{2,}", ctx) if b.strip()]
        if len(blocks) > 1:
            return [{"idx": i + 1, "title": f"doc_{i+1}", "text": b}
                    for i, b in enumerate(blocks)]

    # fallback: single unit
    return [{"idx": 1, "title": "unit_1", "text": ctx}]


def _split_on_marker(text: str, marker_re: str) -> list:
    """Split keeping the marker as the start of each following unit."""
    matches = list(re.finditer(marker_re, text, flags=re.I))
    if not matches:
        return [text]
    units = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        units.append(text[start:end].strip())
    # any preface before the first marker
    if matches[0].start() > 0 and text[:matches[0].start()].strip():
        units.insert(0, text[:matches[0].start()].strip())
    return units


def _wrap_units(parts: list) -> list:
    units = []
    for i, p in enumerate(parts):
        first_line = p.split("\n", 1)[0][:60]
        units.append({"idx": i + 1, "title": first_line.strip(" ="), "text": p})
    return units


# ============================================================
# Base class
# ============================================================
class BaseMethod:
    name = "base"

    def __init__(self, **kwargs):
        self.config = kwargs

    def answer(self, record: dict, model_key: str) -> dict:
        raise NotImplementedError

    # helper for subclasses
    @staticmethod
    def _wrap(prediction: str, usage=None, **extra) -> dict:
        return {"prediction": prediction or "", "usage": usage, "extra": extra}
