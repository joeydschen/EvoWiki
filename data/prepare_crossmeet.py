# -*- coding: utf-8 -*-
"""Convert a CrossMeet release file into the unified record format EvoWiki reads.

Input (the release file, one per language):
    data/CrossMeet-EN.json or data/CrossMeet-ZH.json
        {"meta": {...},
         "projects": [{"project_id": ...,
                       "blueprint": {"meetings": [{"idx": ..., "date": "YYYY-MM-DD"}, ...]},
                       "meetings":  [{"idx": ..., "dialogue": ...}, ...],
                       "qa":        [{"qid": ..., "question": ..., "answer": ...,
                                      "type": ..., "subtype": ..., "evidence": [...],
                                      "reasoning_hops": ..., "involved_entities": [...]},
                                     ...]}]}

Output:
    data/CrossMeet-{ZH,EN}/unified/all.jsonl
        One line per question. The whole project transcript (all meetings) is
        inlined as `context`, so every question can be processed independently.

Usage:
    python data/prepare_crossmeet.py               # both languages (default)
    python data/prepare_crossmeet.py --lang ZH     # one language
"""
import os
import json
import argparse
import datetime
import tempfile

_THIS = os.path.dirname(os.path.abspath(__file__))


def build_records(full: dict, lang: str) -> list:
    """Flatten the project-organised release file into per-question records."""
    projects = full["projects"] if isinstance(full, dict) else full
    recs = []
    seen = set()
    project_ids = set()
    for p in projects:
        pid = p.get("project_id", "")
        if not pid or pid in project_ids:
            raise ValueError("Missing or duplicate project ID")
        project_ids.add(pid)
        meetings = p.get("meetings", [])
        # Per-meeting dates come from the Stage-1 blueprint: they are ISO
        # (YYYY-MM-DD), carry the year and are monotonically increasing.
        # Injecting them into the meeting marker gives EvoWiki an always-parseable
        # chronological anchor, instead of relying on the year-less colloquial
        # date the dialogue may state (e.g. "今天是6月10日").
        bp_meetings = (p.get("blueprint") or {}).get("meetings", [])
        date_by_idx = {m.get("idx"): (m.get("date") or "") for m in bp_meetings}
        if len(date_by_idx) != len(bp_meetings):
            raise ValueError(f"{pid}: duplicate meeting dates for the same index")
        if not meetings or [m.get("idx") for m in meetings] != list(range(1, len(meetings)+1)):
            raise ValueError(f"{pid}: expected meetings numbered from 1 in chronological order")
        blocks = []
        prev = None
        for m in meetings:
            idx = m.get("idx")
            date = date_by_idx.get(idx, "")
            day = datetime.date.fromisoformat(date)
            if prev and day < prev:
                raise ValueError(f"{pid}: meeting dates out of order")
            if not m.get("dialogue", "").strip():
                raise ValueError(f"{pid}: empty dialogue")
            prev = day
            marker = f"===== Meeting {idx} ({date}) ====="
            blocks.append(f"{marker}\n{m.get('dialogue','')}")
        transcript = "\n\n".join(blocks)
        for q in p.get("qa", []):
            if not q.get("qid") or q["qid"] in seen or not q.get("answer") or not q.get("question"):
                raise ValueError(f"{pid}: missing question, answer or unique ID")
            seen.add(q["qid"])
            recs.append({
                "dataset": f"CrossMeet-{lang.upper()}",
                "split": "all",
                "id": q.get("qid", ""),
                "question": q.get("question", ""),
                "answers": [q.get("answer", "")],
                "is_answerable": True,
                "context": transcript,
                "context_kind": "meeting_transcript",
                "question_type": q.get("type"),
                "meta": {
                    "project_id": pid,
                    "subtype": q.get("subtype"),
                    "evidence": q.get("evidence", []),
                    "reasoning_hops": q.get("reasoning_hops"),
                    "involved_entities": q.get("involved_entities", []),
                },
            })
    return recs


def write_jsonl(records, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if not records:
        raise ValueError("No questions found")
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=os.path.dirname(out_path),
                                         delete=False) as f:
            tmp = f.name
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out_path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)
    return len(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", default="ZH,EN", help="EN, ZH or EN,ZH (default; case-insensitive)")
    ap.add_argument("--src", default=None,
                    help="override the input CrossMeet JSON file (single --lang only)")
    ap.add_argument("--out", default=None,
                    help="override the output directory (single --lang only)")
    args = ap.parse_args()

    langs = [x.strip() for x in args.lang.split(",") if x.strip()]
    langs = [x.upper() for x in langs]
    if not langs or any(x not in ("EN", "ZH") for x in langs):
        ap.error("--lang accepts EN, ZH or EN,ZH")
    if (args.src or args.out) and len(langs) != 1:
        ap.error("--src/--out can only be combined with a single --lang")

    for lang in langs:
        dirname = f"CrossMeet-{lang.upper()}"
        src = args.src or os.path.join(_THIS, dirname + ".json")
        if not args.src and not os.path.isfile(src):
            # Support both earlier layouts when the default file is absent.
            for legacy in (os.path.join(os.path.dirname(_THIS), dirname + ".json"),
                           os.path.join(_THIS, dirname, "crossmeet_full.json")):
                if os.path.isfile(legacy):
                    src = legacy
                    break
        out_dir = args.out or os.path.join(_THIS, dirname)
        if not os.path.isfile(src):
            ap.error(f"Missing {src}. Put {dirname}.json in data/ or specify --src.")
        with open(src, encoding="utf-8") as f:
            full = json.load(f)
        recs = build_records(full, lang)
        out_path = os.path.join(out_dir, "unified", "all.jsonl")
        n = write_jsonl(recs, out_path)
        projects = full.get("projects") if isinstance(full, dict) else full
        print(f"CrossMeet-{lang.upper()}: {len(projects)} projects, {n} questions -> {out_path}")


if __name__ == "__main__":
    main()
