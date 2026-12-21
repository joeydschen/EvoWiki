# -*- coding: utf-8 -*-
"""Bounded, thread-safe in-process cache for per-project Wiki builds."""
import hashlib
import os
import threading
from collections import OrderedDict
from concurrent.futures import Future

_MAX = max(0, int(os.environ.get("INDEX_CACHE_MAX", "256")))
_CACHE = OrderedDict()
_PENDING = {}
_LOCK = threading.Lock()


def context_key(context: str, tag: str = "") -> str:
    return hashlib.sha1((tag + "\x00" + (context or "")).encode("utf-8")).hexdigest()


def get_or_build(context: str, tag: str, builder, force_rebuild=False):
    """Share one in-flight build per key, including its exception, among readers.

    Independent projects can build concurrently. Only complete results enter
    the LRU. A forced rebuild skips a completed entry and joins an in-flight
    build, if one exists.
    """
    key = context_key(context, tag)
    with _LOCK:
        if force_rebuild:
            _CACHE.pop(key, None)
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        future = _PENDING.get(key)
        owner = future is None
        if owner:
            future = _PENDING[key] = Future()

    if not owner:
        return future.result()

    try:
        obj = builder()
        if obj is None or getattr(obj, "build_failed_units", None):
            raise RuntimeError("Incomplete Wiki build; retry the failed project")
        with _LOCK:
            if _MAX:
                _CACHE[key] = obj
                while len(_CACHE) > _MAX:
                    _CACHE.popitem(last=False)
        future.set_result(obj)
        return obj
    except BaseException as exc:
        future.set_exception(exc)
        raise
    finally:
        with _LOCK:
            _PENDING.pop(key, None)


def clear():
    """Clear completed entries. Running builds retain their waiting readers."""
    with _LOCK:
        _CACHE.clear()
