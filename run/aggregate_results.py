# -*- coding: utf-8 -*-
"""Report per-run metrics and five-run Judge Accuracy for CrossMeet.

Run python run/aggregate_results.py after evaluating each dataset with --judge
and --tag run1 through --tag run5. Outputs in result/:

  summary.md             per-run tables and five-run scores in percent
  summary.csv            individual runs (metrics as fractions)
  five_run_summary.csv   per-language means and a CrossMeet-only macro mean

Only complete evaluations over the 2,000 released questions per language are
eligible. The two-language mean differs in scope from the six-dataset paper
average. No model calls are made.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

_THIS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_THIS, ".."))
RESULT_ROOT = os.path.join(REPO_ROOT, "result")

METHOD_LABEL = {"EvoWiki": "EvoWiki (ours)"}
DATASET_ORDER = ["CrossMeet-EN", "CrossMeet-ZH"]
TAGS = tuple("run%d" % i for i in range(1, 6))
QUESTIONS = 2000
MACRO = "CrossMeet-only macro"
CONFIG_KEYS = ("build_model", "judge_model", "config_fingerprint")
DATASET_KEYS = ("eval_fingerprint", "wiki_fingerprint")


def load_all(result_root=None):
    rows = []
    pattern = os.path.join(result_root or RESULT_ROOT, "*", "*", "*.metrics.json")
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path, encoding="utf-8") as f:
                row = json.load(f)
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k] for k in ("method", "dataset", "model")
            ):
                raise ValueError("missing method, dataset or model")
            rows.append(row)
        except (OSError, ValueError) as err:
            print(f"Skipping {path}: {err}", file=sys.stderr)
    return rows


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _fmt(x):
    if not _number(x):
        return "-"
    return str((Decimal(str(x)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _run_problem(row):
    """Return the first reason this run cannot contribute to a five-run mean."""
    if row.get("model") != f"{row['reader_model']}.{row['tag']}":
        return "reader or tag mismatch"
    if (row.get("is_full_dataset") is not True or row.get("limit") is not None
            or row.get("dataset_size") != QUESTIONS):
        return "requires all 2,000 questions without --limit"
    if (row.get("judge_complete") is not True or row.get("judge_n") != QUESTIONS
            or row.get("judge_expected") != QUESTIONS or row.get("judge_missing", 0)
            or row.get("n_total", QUESTIONS) != QUESTIONS
            or row.get("n_scored", QUESTIONS) != QUESTIONS or row.get("n_errors", 0)):
        return "incomplete predictions or judgements"
    total, acc = row.get("judge_score_sum"), row.get("judge_acc")
    # Recompute from half-point totals to avoid averaging rounded accuracies.
    if (not _number(total) or not 0 <= total <= QUESTIONS or (2 * total) % 1
            or not _number(acc) or not 0 <= acc <= 1
            or acc not in (total / QUESTIONS, round(total / QUESTIONS, 4))):
        return "missing or inconsistent Judge Accuracy"
    for key in CONFIG_KEYS + DATASET_KEYS:
        if not isinstance(row.get(key), str) or not row[key].strip():
            return "missing " + key
    return None


def _check_runs(runs):
    """Check one language only. Wiki and dataset fingerprints are language-specific."""
    if len(runs) != len({r["tag"] for r in runs}):
        return "duplicate run tags"
    by_tag = {r["tag"]: r for r in runs}
    missing = [tag for tag in TAGS if tag not in by_tag]
    if missing:
        return "missing " + ", ".join(missing)
    for tag in TAGS:
        error = _run_problem(by_tag[tag])
        if error:
            return f"{tag}: {error}"
    for key in CONFIG_KEYS + DATASET_KEYS:
        if len({r[key] for r in runs}) != 1:
            return "inconsistent " + key
    return None


def five_run_summary(rows):
    """Group by method, reader and language. Leave ineligible scores blank."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        tag, reader = row.get("tag"), row.get("reader_model")
        if (row["dataset"] in DATASET_ORDER and tag in TAGS
                and isinstance(reader, str) and reader):
            groups[row["method"], reader][row["dataset"]].append(row)

    # Readers compared for the same dataset must share one offline build.
    shared = defaultdict(set)
    for (method, reader), datasets in groups.items():
        for ds, runs in datasets.items():
            if _check_runs(runs) is None:
                shared[method, ds].add((runs[0]["build_model"], runs[0]["wiki_fingerprint"]))

    output = []
    for (method, reader), datasets in sorted(groups.items()):
        def emit(dataset, error, value=None):
            output.append({
                "method": method, "reader_model": reader, "dataset": dataset,
                "judge_acc": value,
                "judge_acc_pct": round(value * 100, 6) if value is not None else None,
                "status": error or "complete",
            })

        means, configs = [], set()
        for ds in DATASET_ORDER:
            runs = datasets[ds]
            error = _check_runs(runs)
            if not error and len(shared[method, ds]) > 1:
                error = "readers used different offline Wikis"
            if error:
                emit(ds, error)
                continue
            mean = sum(r["judge_score_sum"] for r in runs) / (QUESTIONS * len(TAGS))
            emit(ds, None, mean)
            means.append(mean)
            configs.add(tuple(runs[0][key] for key in CONFIG_KEYS))

        if len(means) != len(DATASET_ORDER):
            emit(MACRO, "requires both language means")
        elif len(configs) != 1:
            emit(MACRO, "different configurations across languages")
        else:
            emit(MACRO, None, round(sum(means) / len(means), 8))
    return output


def build_tables(rows, summary=None):
    if summary is None:
        summary = five_run_summary(rows)
    md = [
        "# Experiment Results\n",
        "## Five-run Judge Accuracy (%)\n",
        "The CrossMeet-only macro gives equal weight to English and Chinese. "
        "The paper's macro average covers six datasets.\n",
    ]
    if summary:
        md += ["| Method | Reader | Dataset | Mean (%) | Status |", "|---|---|---|---:|---|"]
        for row in summary:
            md.append(f"| {row['method']} | {row['reader_model']} | {row['dataset']} "
                      f"| {_fmt(row['judge_acc'])} | {row['status']} |")
    else:
        md.append("No eligible run tags found. Evaluate with --judge and --tag run1 through run5.")

    models = sorted({r["model"] for r in rows})
    datasets = [d for d in DATASET_ORDER if any(r["dataset"] == d for r in rows)]
    datasets += sorted({r["dataset"] for r in rows if r["dataset"] not in DATASET_ORDER})
    methods = sorted({r["method"] for r in rows})
    index = {(r["method"], r["dataset"], r["model"]): r for r in rows}
    md += ["\n## Individual runs\n",
           "Numbers are percentages. EM = exact match, F1 = token F1, "
           "Cover = cover-EM (gold contained in prediction). "
           "These tables can include limited runs. See summary.csv for coverage.\n"]

    for model in models:
        md.append(f"\n## Model: `{model}`\n")
        for metric in ("em", "f1", "cover_em", "judge_acc"):
            if metric == "judge_acc" and not any(
                    r.get("judge_acc") is not None for r in rows if r["model"] == model):
                continue
            md.append(f"\n### {metric.upper()} (rows = method, columns = dataset)\n")
            md.append("| Method | " + " | ".join(datasets) + " |")
            md.append("|" + "---|" * (len(datasets) + 1))
            for me in methods:
                cells = []
                for ds in datasets:
                    row = index.get((me, ds, model), {})
                    source = row if metric == "judge_acc" else row.get("overall") or {}
                    cells.append(_fmt(source.get(metric)))
                md.append(f"| {METHOD_LABEL.get(me, me)} | " + " | ".join(cells) + " |")

        for ds in DATASET_ORDER:
            values = {me: index.get((me, ds, model), {}).get("by_question_type") or {}
                      for me in methods}
            qtypes = sorted({qt for data in values.values() for qt in data})
            if not qtypes:
                continue
            md.append(f"\n### {ds} — cover_em by question type\n")
            md.append("| Method | " + " | ".join(qtypes) + " |")
            md.append("|" + "---|" * (len(qtypes) + 1))
            for me in methods:
                cells = [_fmt(values[me].get(qt, {}).get("cover_em")) for qt in qtypes]
                md.append(f"| {METHOD_LABEL.get(me, me)} | " + " | ".join(cells) + " |")
    return "\n".join(md) + "\n"


def write_csv(rows, path):
    columns = ["method", "dataset", "model", "n_scored", "em", "f1", "cover_em",
               "judge_acc", "elapsed_sec", "reader_model", "tag", "build_model",
               "judge_model", "is_full_dataset", "dataset_size", "judge_n",
               "judge_expected", "judge_missing", "judge_complete", "judge_score_sum", "judge_acc_partial",
               "abstentions", "n_answerable_scored", "abstention_rate",
               "wiki_fingerprint", "eval_fingerprint", "config_fingerprint"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **(row.get("overall") or {})})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", default=RESULT_ROOT,
                        help="result directory with method/dataset/*.metrics.json")
    root = parser.parse_args(argv).result_dir
    rows = load_all(root)
    if not os.path.isdir(root):
        print("No result directory found. Run experiments first.")
        return
    if not rows:
        print("No usable metrics found. Clearing summary tables.")
    summary = five_run_summary(rows)
    with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
        f.write(build_tables(rows, summary))
    write_csv(rows, os.path.join(root, "summary.csv"))
    with open(os.path.join(root, "five_run_summary.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method", "reader_model", "dataset", "judge_acc", "judge_acc_pct", "status"])
        writer.writeheader()
        writer.writerows(summary)
    print(f"Wrote summary.md, summary.csv and five_run_summary.csv under {root} "
          f"({len(rows)} individual runs).")
    for row in summary:
        if row["judge_acc"] is None:
            print(f"Skipped {row['method']} / {row['reader_model']} / "
                  f"{row['dataset']}: {row['status']}")


if __name__ == "__main__":
    main()
