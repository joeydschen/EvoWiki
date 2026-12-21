# -*- coding: utf-8 -*-
"""Read a fixed Wiki and evaluate answer text. Use one distinct --tag per run.

Examples:
  python run/run_experiment.py --method EvoWiki --dataset CrossMeet-EN --model deepseek-v4 --judge --tag run1
  python run/run_experiment.py --method EvoWiki --dataset CrossMeet-EN --model deepseek-v4 --judge-only --tag run1
"""
import argparse
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

_THIS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_THIS, ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "method"))
sys.path.insert(0, _THIS)

from common import data_loader, metrics, io_utils, llm_api, wiki_store  # noqa: E402
from common.io_utils import fingerprint  # noqa: E402
import registry  # noqa: E402
from aggregate_results import QUESTIONS  # noqa: E402


def _key(model, tag):
    io_utils.component(model)
    return f"{model}.{io_utils.component(tag)}" if tag is not None else model


def _records(dataset, limit):
    if limit is not None and limit < 1:
        raise ValueError("--limit must be positive.")
    rows = data_loader.load_dataset(dataset, limit=limit)
    if any(r["dataset"] != dataset for r in rows):
        raise ValueError("Dataset mismatch in prepared records.")
    if limit is None and len(rows) != QUESTIONS:
        raise ValueError(f"Expected {QUESTIONS} questions. Use --limit for a diagnostic run.")
    by_id = {r["id"]: r for r in rows}
    if not by_id or len(by_id) != len(rows) or not all(by_id):
        raise ValueError("Evaluation requires non-empty, unique question IDs.")
    return by_id


def _code_version(*files):
    return fingerprint(*[hashlib.sha256((Path(REPO_ROOT) / f).read_bytes()).hexdigest()
                         for f in files])


def _model_version(name):
    # Store only a digest. Preserve neither credentials nor endpoint URLs in results.
    cfg = llm_api.resolve_model(name)
    fields = ("api_model", "base_url", "is_reasoning", "ctx_tokens", "thinking_toggle")
    return fingerprint(name, {k: cfg.get(k) for k in fields})


def _generation_version(method, reader, builder):
    source = _code_version("method/EvoWiki/method.py", "method/EvoWiki/dataset_prompts.py",
                           "method/common/base_method.py", "method/common/llm_api.py",
                           "method/common/wiki_store.py")
    return fingerprint(method, source, _model_version(reader), _model_version(builder))


def _input_id(r):
    return fingerprint(r["dataset"], r["id"], r["question"], r.get("context", ""),
                       r.get("meta", {}).get("project_id"))


def _project(r):
    return r.get("meta", {}).get("project_id") or wiki_store.context_sha1(r["context"])


def _predictions(key, records, generation_fp, method=None):
    """Resume only this configuration and the latest successful row for each id.

    A generation resume also verifies the current offline Wiki. Judge-only runs
    can use saved predictions without access to the Builder or the Wiki store.
    """
    current, checked = {}, {}
    for p in io_utils.load_preds(*key):
        r = records.get(p["id"])
        if (not r or p.get("error") or not p.get("prediction")
                or p.get("generation_fp") != generation_fp
                or p.get("input_fp") != _input_id(r) or not p.get("wiki_id")):
            continue
        if method is not None:
            project = _project(r)
            if project not in checked:
                cfg = method.build_config()
                meta = wiki_store.meta(r["context"], method.build_model, r["dataset"],
                                       build_config=cfg)
                checked[project] = (meta.get("wiki_sha256")
                                    if meta and meta.get("status") == "ok" else None)
            if p["wiki_id"] != checked[project]:
                continue
        current[p["id"]] = p
    return current


def _stream(items, work, writer, workers, label):
    def emit(i, row):
        writer.write(row)
        status = row.get("error") or "OK"
        print(f"  [{label} {i}/{len(items)}] {row['id']} {status}", flush=True)

    if workers == 1:
        for i, item in enumerate(items, 1):
            emit(i, work(item))
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            pending = [ex.submit(work, item) for item in items]
            for i, future in enumerate(as_completed(pending), 1):
                emit(i, future.result())


def _summary(info, records, predictions):
    selected = [r for k, r in records.items() if k in predictions]
    scored = [metrics.score_record(predictions[r["id"]]["prediction"], r) for r in selected]
    # An explicit abstention is a valid prediction, distinct from a failed call.
    answerable = [r for r in selected if r.get("is_answerable", True)]
    abstained = sum(predictions[r["id"]]["prediction"] == "Unanswerable" for r in answerable)
    projects = {}
    for r in selected:
        wid = predictions[r["id"]]["wiki_id"]
        if projects.setdefault(_project(r), wid) != wid:
            raise ValueError("Multiple Wiki versions for one project. Rebuild and rerun with --overwrite.")
    return dict(info, n_total=len(records), n_scored=len(scored),
                n_errors=len(records) - len(scored),
                wiki_fingerprint=fingerprint(sorted(projects.items())) if projects else None,
                abstentions=abstained, n_answerable_scored=len(answerable),
                abstention_rate=abstained / len(answerable) if answerable else None,
                overall=metrics.aggregate(scored),
                by_question_type=metrics.aggregate_by_type(selected, scored))


def run_triple(method_name, dataset_name, model_key,
               limit=None, resume=True, overwrite=False, workers=4,
               build_model=None, tag=None):
    """Run one reader pass. Cached predictions include evidence for auditing."""
    store_key = _key(model_key, tag)
    key = method_name, dataset_name, store_key
    overwrite = overwrite or not resume
    if not llm_api.is_enabled(model_key):
        raise ValueError(f"Reader '{model_key}' is not configured.")
    records = _records(dataset_name, limit)
    method = registry.build_method(method_name, **({"build_model": build_model} if build_model else {}))
    builder = method.build_model or model_key
    if not llm_api.is_enabled(builder):
        raise ValueError("Use the original Builder configuration to verify cached Wikis.")
    version = _generation_version(method_name, model_key, builder)
    done = {} if overwrite else _predictions(key, records, version, method)
    todo = [r for k, r in records.items() if k not in done]
    info = dict(method=method_name, dataset=dataset_name, model=store_key,
                reader_model=model_key, build_model=builder, tag=tag, generation_fp=version,
                limit=limit, is_full_dataset=limit is None,
                dataset_size=len(records) if limit is None else None)
    print(f"Reader {key}: {len(todo)} to run, {len(done)} cached", flush=True)
    t0 = time.monotonic()

    def predict(r):
        row = dict(id=r["id"], question_type=r.get("question_type"), project_id=_project(r),
                   generation_fp=version, input_fp=_input_id(r))
        try:
            output = method.answer(r, model_key)
            extra = output["extra"]
            answer = output["prediction"]
            if not isinstance(answer, str) or not answer.strip() or not extra.get("wiki_id"):
                raise ValueError("Missing answer text or Wiki identifier.")
            return dict(row, prediction=answer, usage=output.get("usage"),
                        extra={k: v for k, v in extra.items()
                               if k not in {"wiki_id", "supporting_state_ids", "trace"}},
                        wiki_id=extra["wiki_id"], supporting_state_ids=extra["supporting_state_ids"],
                        trace=extra["trace"])
        except Exception as exc:
            return dict(row, prediction="", error=f"{type(exc).__name__}: {exc}")

    # Do not leave an old complete score visible if a new run is interrupted.
    io_utils.save_metrics(*key, dict(info, n_total=len(records), judge_complete=False))
    with io_utils.PredWriter(*key, overwrite=overwrite) as writer:
        _stream(todo, predict, writer, workers, "read")
    predictions = _predictions(key, records, version)
    result = _summary(info, records, predictions)
    result["elapsed_sec"] = round(time.monotonic() - t0, 2)
    io_utils.save_metrics(*key, result)
    print(f"  scored {result['n_scored']}/{result['n_total']} predictions")
    return result


def judge_triple(method_name, dataset_name, model_key,
                 judge_model="gemini-3.1-pro", workers=4, overwrite=False, tag=None, limit=None):
    """Only fully scored, unrestricted evaluations get a reportable Judge Accuracy."""
    key = method_name, dataset_name, _key(model_key, tag)
    if not llm_api.is_enabled(judge_model):
        raise ValueError(f"Judge '{judge_model}' is not configured.")
    previous = io_utils.load_metrics(*key)
    if not previous or not previous.get("generation_fp"):
        raise ValueError("No prediction manifest for this tag. Run the reader first.")
    if limit is None:
        limit = previous.get("limit")
    records = _records(dataset_name, limit)
    version = previous["generation_fp"]
    preds = _predictions(key, records, version)
    info = {k: previous[k] for k in ("method", "dataset", "model", "reader_model",
                                      "build_model", "tag", "generation_fp", "dataset_size")}
    info.update(limit=limit, is_full_dataset=limit is None,
                elapsed_sec=previous.get("elapsed_sec", 0))
    # Invalidate a previous score before replacing grades.
    io_utils.save_metrics(*key, dict(info, n_total=len(records), judge_complete=False))
    summary = _summary(info, records, preds)
    config = fingerprint(version, _model_version(judge_model), _code_version(
        "method/common/metrics.py", "run/run_experiment.py"))
    labels = {k: fingerprint(_input_id(r), r["answers"], r.get("is_answerable", True),
                             r.get("question_type")) for k, r in records.items()}
    eval_fp = fingerprint(config, dataset_name, labels)
    # Grade the current answer only, never the trace or provenance metadata.
    def score_key(k):
        return fingerprint(config, labels[k], preds[k]["prediction"])

    def valid(j, k):
        return (bool(j) and not j.get("error") and j.get("score_fp") == score_key(k)
                and metrics.valid_grade(j.get("judge_correct")))

    cached = {} if overwrite else io_utils.load_judges(*key)
    todo = [k for k in preds if not valid(cached.get(k), k)]

    def judge(k):
        r, pred = records[k], preds[k]["prediction"]
        row = dict(id=k, question_type=r.get("question_type"), judge_model=judge_model,
                   score_fp=score_key(k), pred_fp=io_utils.pred_fp(pred))
        try:
            if not r.get("is_answerable", True):
                return dict(row, judge_correct=metrics.score_record(pred, r)["em"],
                            method="string_abstain")
            if not r["answers"]:
                raise ValueError("Missing reference answer.")
            grade = metrics.judge_answer(r["question"], r["answers"], pred, judge_model=judge_model)
            return dict(row, judge_correct=grade["correct"],
                        scores={d: grade.get(d) for d in ("accuracy", "completeness", "factuality")})
        except Exception as exc:
            return dict(row, error=f"{type(exc).__name__}: {exc}")

    with io_utils.JsonlWriter(io_utils.judge_path(*key), overwrite=overwrite) as writer:
        _stream(todo, judge, writer, workers, "judge")
    current = io_utils.load_judges(*key)
    by_type = {}
    for k in preds:
        if valid(current.get(k), k):
            qt = records[k].get("question_type") or "unknown"
            by_type.setdefault(qt, []).append(current[k]["judge_correct"])
    counts = {qt: len(x) for qt, x in by_type.items()}
    means = {qt: sum(x) / len(x) for qt, x in by_type.items()}
    n, expected = sum(counts.values()), len(records)
    total = sum(sum(x) for x in by_type.values())
    complete = n == expected and limit is None
    summary.update(judge_model=judge_model, config_fingerprint=config, eval_fingerprint=eval_fp,
                   judge_n=n, judge_expected=expected, judge_missing=expected - n,
                   judge_complete=complete, judge_score_sum=total,
                   judge_acc=total / n if complete else None,
                   judge_acc_partial=total / n if n and not complete else None,
                   judge_acc_by_type=means, judge_n_by_type=counts)
    io_utils.save_metrics(*key, summary)
    print(f"  judge_acc={summary['judge_acc']} scored={n}/{expected} complete={complete}")
    return summary["judge_acc"]


def _positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def _expand(value, choices):
    if value == "all":
        return list(choices)
    return list(dict.fromkeys(v.strip() for v in value.split(",") if v.strip()))


def main():
    ap = argparse.ArgumentParser(description="Evaluate EvoWiki on the prepared datasets.")
    ap.add_argument("--method", required=True, help="method, comma-list or all")
    ap.add_argument("--dataset", required=True, help="dataset, comma-list or all")
    ap.add_argument("--model", required=True, help="reader alias, comma-list or all enabled readers")
    ap.add_argument("--limit", type=_positive, help="first N questions, for diagnostics only")
    ap.add_argument("--workers", type=_positive, default=4)
    ap.add_argument("--overwrite", "--no-resume", action="store_true",
                    help="regenerate predictions and invalidate prior scores")
    ap.add_argument("--build-model", help="fixed Builder model for the selected readers")
    ap.add_argument("--judge", action="store_true", help="evaluate the generated answers")
    ap.add_argument("--judge-model", default="gemini-3.1-pro")
    ap.add_argument("--judge-only", action="store_true", help="grade existing predictions only")
    ap.add_argument("--overwrite-judge", action="store_true", help="discard cached grades")
    ap.add_argument("--tag", help="separate repeated runs, e.g. run1")
    args = ap.parse_args()
    if args.judge_only and (args.overwrite or args.build_model):
        ap.error("--judge-only reads stored predictions. Omit --build-model and use --overwrite-judge to regrade.")
    grading = args.judge or args.judge_only
    if args.overwrite_judge and not grading:
        ap.error("--overwrite-judge requires --judge or --judge-only.")
    if grading and not llm_api.is_enabled(args.judge_model):
        ap.error(f"Judge '{args.judge_model}' is not configured.")
    methods = _expand(args.method, registry.available_methods())
    datasets = _expand(args.dataset, data_loader.available_datasets())
    readers = [m for m in llm_api.enabled_models() if m != "gemini-3.1-pro"]
    models = _expand(args.model, readers)
    if not methods or set(methods) - set(registry.available_methods()):
        ap.error("Select a registered method.")
    if not datasets or set(datasets) - set(data_loader.available_datasets()):
        ap.error("Select a prepared dataset.")
    if not models or (not args.judge_only and not all(map(llm_api.is_enabled, models))):
        ap.error("Select a configured reader model.")
    failed = False
    for model in models:
        for ds in datasets:
            for method in methods:
                try:
                    k = method, ds, _key(model, args.tag)
                    if not args.judge_only:
                        result = run_triple(method, ds, model, limit=args.limit, tag=args.tag,
                                            overwrite=args.overwrite, workers=args.workers,
                                            build_model=args.build_model)
                        failed |= bool(result["n_errors"])
                    if grading:
                        judge_triple(method, ds, model, judge_model=args.judge_model,
                                     workers=args.workers, tag=args.tag, limit=args.limit,
                                     overwrite=args.overwrite or args.overwrite_judge)
                        failed |= bool(io_utils.load_metrics(*k)["judge_missing"])
                except Exception as exc:
                    failed = True
                    print(f"[ERROR] {method}/{ds}/{model}: {exc}", file=sys.stderr)
    if failed:
        raise SystemExit("Incomplete evaluation. Correct the error and resume with the same tag.")


if __name__ == "__main__":
    main()
