# -*- coding: utf-8 -*-
"""Versioned offline Wikis shared by all Readers of a project.

Files live at wiki_store/<builder>/<dataset>/<sha1(context)>.json. The path
is only a locator. Validate the contents, schema, Builder settings and status
before handing any Wiki to a Reader. Old and corrupt files are retryable.
"""
import datetime
import hashlib
import json
import os
import tempfile

_THIS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
STORE_DIR = os.path.join(REPO_ROOT, "wiki_store")
SCHEMA_VERSION = 2


def context_sha1(context: str) -> str:
    return hashlib.sha1((context or "").encode("utf-8")).hexdigest()


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                     allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def build_fingerprint(build_model, build_config=None):
    """Include the resolved model and request settings, never API keys."""
    from . import llm_api

    cfg = llm_api.MODEL_REGISTRY.get(build_model, {})
    return _digest({
        "schema": SCHEMA_VERSION, "alias": build_model,
        "api_model": cfg.get("api_model"),
        "endpoint": (cfg.get("base_url") or "").rstrip("/"),
        "thinking_toggle": cfg.get("thinking_toggle"),
        "is_reasoning": cfg.get("is_reasoning"),
        "settings": build_config or {},
    })


def wiki_fingerprint(wiki_or_dict):
    """Hash the Wiki and the order of its cards as seen by the Reader."""
    data = wiki_or_dict if isinstance(wiki_or_dict, dict) else wiki_or_dict.to_dict()
    return _digest([list(data["entities"]), data])


def _safe(name: str, default: str) -> str:
    name = name or default
    if name in (".", ".."):
        raise ValueError("Invalid cache directory name")
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name)


def wiki_path(context: str, build_model: str, dataset: str = None) -> str:
    return os.path.join(STORE_DIR, _safe(build_model, "default"),
                        _safe(dataset, "_unknown"), context_sha1(context) + ".json")


def exists(context: str, build_model: str, dataset: str = None) -> bool:
    """Whether a file exists. Use status() to check that it is usable."""
    return os.path.isfile(wiki_path(context, build_model, dataset))


def _valid_fact(v, total):
    if not isinstance(v, dict):
        return False
    if any(not isinstance(v.get(k), str) or not v[k].strip() for k in ("value", "evidence")):
        return False
    if v.get("operation") not in ("add", "modify", "override", "conflict", "supplement"):
        return False
    m = v.get("meeting")
    if type(m) is not int or m < 1 or (total is not None and m > total):
        return False
    spans = v.get("spans")
    if not isinstance(spans, list) or not spans:
        return False
    for span in spans:
        if (not isinstance(span, dict) or type(span.get("start")) is not int
                or type(span.get("end")) is not int or not isinstance(span.get("text"), str)
                or not span["text"] or span["start"] < 0
                or span["end"] - span["start"] != len(span["text"])):
            return False
    return v["evidence"] == "\n".join(span["text"] for span in spans)


def _valid_wiki(wiki, total_units):
    """Check each interval and edge against the preceding resolved version."""
    if not isinstance(wiki, dict) or not isinstance(wiki.get("entities"), dict):
        return False
    if total_units is not None and (type(total_units) is not int or total_units < 1):
        return False
    seen = set()
    for key, versions in wiki["entities"].items():
        if not isinstance(versions, list) or not versions:
            return False
        previous, last = None, 0
        for v in versions:
            if not _valid_fact(v, total_units):
                return False
            if any(not isinstance(v.get(k), str) or not v[k].strip()
                   for k in ("state_id", "entity", "attribute")):
                return False
            pair = json.dumps([v["entity"], v["attribute"]], ensure_ascii=False, separators=(",", ":"))
            if key != pair or v["state_id"] in seen or v["meeting"] < last:
                return False
            seen.add(v["state_id"])
            last = v["meeting"]
            life = v.get("lifecycle")
            if life == "Overturned":
                end = v.get("valid_until")
                if type(end) is not int or end <= last:
                    return False
            elif life not in ("Pending", "Active") or "valid_until" in v:
                return False
            if not isinstance(v.get("supplements"), list):
                return False
            if life == "Pending":
                if v.get("replaces") != [] or v["supplements"]:
                    return False
                continue
            if v["operation"] == "conflict":
                return False
            if previous is None:
                if v.get("replaces") != []:
                    return False
            elif (v.get("replaces") != [previous["state_id"]]
                  or previous.get("valid_until") != last
                  or v["operation"] not in ("modify", "override")):
                return False
            prev_detail = last
            for d in v["supplements"]:
                if (not _valid_fact(d, total_units) or d["operation"] != "supplement"
                        or d["meeting"] < prev_detail
                        or ("valid_until" in v and d["meeting"] > v["valid_until"])):
                    return False
                prev_detail = d["meeting"]
            previous = v
        if previous and previous["lifecycle"] != "Active":
            return False
    return True


def save(context: str, build_model: str, wiki, dataset: str = None,
         failed_units=None, total_units=None, build_config=None):
    """Atomically replace a project file. Failed projects remain retryable."""
    path = wiki_path(context, build_model, dataset)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    failed = list(failed_units or getattr(wiki, "build_failed_units", []) or [])
    data = wiki.to_dict()
    if not failed and not _valid_wiki(data, total_units):
        raise ValueError("Cannot cache a Wiki with malformed state records")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "build_model": build_model,
        "model_fingerprint": build_fingerprint(build_model),
        "build_fingerprint": build_fingerprint(build_model, build_config),
        "dataset": dataset,
        "context_sha1": context_sha1(context),
        "n_entities": len(data["entities"]),
        "status": "failed" if failed else "ok",
        "failed_units": failed,
        "total_units": total_units,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "wiki_sha256": wiki_fingerprint(data),
        "wiki": data,
    }
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=directory, encoding="utf-8",
                                         suffix=".tmp", delete=False) as f:
            tmp = f.name
            json.dump(payload, f, ensure_ascii=False, allow_nan=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    return path


def _read(context, build_model, dataset, build_config):
    path = wiki_path(context, build_model, dataset)
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {"status": "failed", "reason": "unreadable"}
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        return {"status": "failed", "reason": "obsolete schema"}
    if (payload.get("context_sha1") != context_sha1(context)
            or payload.get("dataset") != dataset or payload.get("build_model") != build_model):
        return {"status": "failed", "reason": "project mismatch"}
    if (build_config is not None
            and payload.get("build_fingerprint") != build_fingerprint(build_model, build_config)):
        return {"status": "failed", "reason": "Builder settings changed"}
    if payload.get("status") != "ok" or payload.get("failed_units") != []:
        return {"status": "failed", "reason": "incomplete build",
                "failed_units": payload.get("failed_units", [])}
    data = payload.get("wiki")
    try:
        if (_valid_wiki(data, payload.get("total_units"))
                and payload.get("n_entities") == len(data["entities"])
                and payload.get("wiki_sha256") == wiki_fingerprint(data)):
            return payload
    except ValueError:
        pass
    return {"status": "failed", "reason": "invalid contents or checksum"}


def meta(context: str, build_model: str, dataset: str = None, build_config=None):
    """Read metadata. Omit build_config to inspect without Builder credentials."""
    payload = _read(context, build_model, dataset, build_config)
    if payload is not None:
        payload.pop("wiki", None)
    return payload


def status(context: str, build_model: str, dataset: str = None, build_config=None):
    """Return 'ok', 'failed' (including stale/incompatible), or None if absent."""
    info = meta(context, build_model, dataset, build_config)
    return info["status"] if info is not None else None


def load_dict(context: str, build_model: str, dataset: str = None, build_config=None):
    """Return a valid Wiki for the requested configuration, or None."""
    payload = _read(context, build_model, dataset, build_config)
    if not payload or payload["status"] != "ok":
        return None
    if payload.get("model_fingerprint") != build_fingerprint(build_model):
        return None
    return payload["wiki"]
