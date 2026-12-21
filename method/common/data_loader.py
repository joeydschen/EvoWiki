# -*- coding: utf-8 -*-
"""Load the unified benchmark datasets produced by data/prepare_crossmeet.py.

Every dataset exposes the same record schema:
  dataset, split, id, question, answers (list[str]), is_answerable,
  context (str), context_kind, question_type, meta (dict)

The loader also knows, for each dataset, which unified file is the *paper*
evaluation split, so the runner can address a dataset by a short name.
"""
import os
import json

# repo root = .../EvoWiki
_THIS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data")

# short dataset name -> unified jsonl path (paper evaluation split)
DATASET_FILES = {
    "CrossMeet-ZH": "CrossMeet-ZH/unified/all.jsonl",
    "CrossMeet-EN": "CrossMeet-EN/unified/all.jsonl",
}


def dataset_path(name: str) -> str:
    if name not in DATASET_FILES:
        raise KeyError(f"unknown dataset '{name}'. Available: {list(DATASET_FILES)}")
    return os.path.join(DATA_DIR, DATASET_FILES[name])


def available_datasets() -> list:
    return list(DATASET_FILES.keys())


def load_dataset(name: str, limit: int = None) -> list:
    """Load a unified dataset as a list of dict records.

    limit: if set, only the first N records (useful for dry-run / debugging).
    """
    path = dataset_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(f"dataset file not found: {path}\n"
                                f"Run data/prepare_crossmeet.py first.")
    records = []
    contexts = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            record["context"] = contexts.setdefault(record["context"], record["context"])
            records.append(record)
            if limit and len(records) >= limit:
                break
    return records


def iter_dataset(name: str):
    path = dataset_path(name)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
