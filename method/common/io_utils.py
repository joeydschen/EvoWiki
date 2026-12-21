# -*- coding: utf-8 -*-
"""Streaming result files. When an id is retried, the latest row wins."""
import hashlib
import json
import os
import re
import threading
import warnings

_THIS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
RESULT_ROOT = os.path.join(REPO_ROOT, "result")


def component(name):
    """Run labels and model aliases are single filename components."""
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name) or name in {".", ".."}:
        raise ValueError(f"Invalid result name {name!r}. Use letters, digits, '.', '_' or '-'.")
    return name


def run_dir(method, dataset):
    d = os.path.join(RESULT_ROOT, component(method), component(dataset))
    os.makedirs(d, exist_ok=True)
    return d


def preds_path(method, dataset, model):
    return os.path.join(run_dir(method, dataset), f"{component(model)}.preds.jsonl")


def metrics_path(method, dataset, model):
    return os.path.join(run_dir(method, dataset), f"{component(model)}.metrics.json")


def judge_path(method, dataset, model):
    return os.path.join(run_dir(method, dataset), f"{component(model)}.judge.jsonl")


def fingerprint(*values):
    """Stable identifier for cache inputs. Never persist endpoint credentials."""
    data = json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def pred_fp(prediction):
    return fingerprint(prediction)


def _latest_rows(path):
    """Keep the latest result even when a retry failed. Reject corrupt files."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, "rb") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                out[row["id"]] = row
            except (ValueError, TypeError, KeyError) as exc:
                # A process interruption may leave a torn last line. The writer
                # repairs that tail on resume. Never silently skip interior rows.
                if not line.endswith(b"\n"):
                    warnings.warn(f"Ignoring interrupted write at {path}:{lineno}")
                    break
                raise ValueError(f"Invalid record at {path}:{lineno}") from exc
    return out


def load_preds(method, dataset, model):
    return list(_latest_rows(preds_path(method, dataset, model)).values())


def load_judges(method, dataset, model):
    return _latest_rows(judge_path(method, dataset, model))


def load_done_ids(method, dataset, model):
    return {p["id"] for p in load_preds(method, dataset, model)
            if not p.get("error") and p.get("prediction")}


def load_judged_fps(method, dataset, model):
    return {k: j["pred_fp"] for k, j in load_judges(method, dataset, model).items()
            if not j.get("error") and j.get("pred_fp")}


def load_judged_ids(method, dataset, model):
    return set(load_judged_fps(method, dataset, model))


def _repair_tail(path):
    with open(path, "rb+") as f:
        if not f.seek(0, os.SEEK_END):
            return
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        for line in f:
            if not line.endswith(b"\n"):
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and "id" in row:
                        f.write(b"\n")
                        return
                except ValueError:
                    pass
                f.truncate(f.tell() - len(line))


class JsonlWriter:
    """Thread-safe JSONL writer. Flush each item so a failed run can resume."""

    def __init__(self, path, overwrite=False):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if not overwrite and os.path.exists(path):
            _repair_tail(path)
        self._lock = threading.Lock()
        self._fh = open(path, "w" if overwrite else "a", encoding="utf-8")

    def write(self, record):
        line = json.dumps(record, ensure_ascii=False, allow_nan=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PredWriter(JsonlWriter):
    def __init__(self, method, dataset, model, overwrite=False):
        super().__init__(preds_path(method, dataset, model), overwrite)


def save_metrics(method, dataset, model, metrics):
    path = metrics_path(method, dataset, model)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, path)
    return path


def load_metrics(method, dataset, model):
    path = metrics_path(method, dataset, model)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)
