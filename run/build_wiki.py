# -*- coding: utf-8 -*-
"""Build and cache one chronological Wiki per project, shared by all Readers.

By default, resume missing, failed or incompatible Wikis. --retry-failed skips
missing projects and --rebuild forces a full refresh. Independent projects
run in parallel. Meetings within a project are always processed in order.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_THIS = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(_THIS, ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "method"))

from common import data_loader, llm_api, wiki_store  # noqa: E402
from EvoWiki.method import EvoWikiMethod  # noqa: E402


def _projects(dataset, limit):
    """Keep one example per distinct project without loading the full JSONL."""
    projects = {}
    for record in data_loader.iter_dataset(dataset):
        context = record.get("context") or ""
        if not context.strip():
            raise ValueError(f"Empty project context for {record.get('id')!r}")
        if record.get("dataset") != dataset:
            raise ValueError(f"Expected {dataset}, got {record.get('dataset')!r}")
        key = wiki_store.context_sha1(context)
        projects.setdefault(key, record)
        if limit and len(projects) >= limit:
            break
    if not projects:
        raise ValueError(f"No projects in {dataset}")
    return projects


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, help="Dataset, comma-list or 'all'")
    ap.add_argument("--limit", type=int, help="First N distinct projects per dataset")
    ap.add_argument("--build-model", default="deepseek-v4", help="Builder alias")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rebuild", action="store_true", help="Rebuild all selected projects")
    mode.add_argument("--retry-failed", action="store_true",
                      help="Rebuild only failed, obsolete or corrupted project files")
    ap.add_argument("--project-workers", type=int, default=4, help="Concurrent projects")
    args = ap.parse_args(argv)
    if args.project_workers < 1 or (args.limit is not None and args.limit < 1):
        ap.error("--limit and --project-workers must be positive")
    available = data_loader.available_datasets()
    datasets = (available if args.dataset == "all" else
                list(dict.fromkeys(ds.strip() for ds in args.dataset.split(","))))
    if not datasets or any(ds not in available for ds in datasets):
        ap.error("Choose from " + ", ".join(available))
    if not llm_api.is_enabled(args.build_model):
        ap.error(f"Configure the Builder model '{args.build_model}' first")

    model = args.build_model
    method = EvoWikiMethod(build_model=model, build_verbose=True)
    config = method.build_config()
    successes = failures = skipped = 0

    def build_project(record, short_id):
        start = time.monotonic()
        wiki = method.build_wiki_to_store(record, model, force_rebuild=True, log_tag=short_id)
        info = wiki_store.meta(record["context"], model, record["dataset"], build_config=config)
        if (not info or info["status"] != "ok"
                or info["wiki_sha256"] != wiki_store.wiki_fingerprint(wiki)):
            raise RuntimeError("Failed to persist the complete Wiki")
        return len(wiki.names()), time.monotonic() - start

    for ds in datasets:
        try:
            projects = _projects(ds, args.limit)
        except (ValueError, OSError) as exc:
            print(f"[ERROR] {ds}: {exc}", file=sys.stderr)
            failures += 1
            continue
        todo = {}
        for key, record in projects.items():
            st = wiki_store.status(record["context"], model, ds, build_config=config)
            if not args.rebuild and (st == "ok" or (args.retry_failed and st is None)):
                skipped += 1
                continue
            todo[key] = record
        print(f"{ds}: {len(todo)} of {len(projects)} projects to build", flush=True)
        with ThreadPoolExecutor(max_workers=args.project_workers) as pool:
            jobs = {pool.submit(build_project, rec, key[:10]): key[:10]
                    for key, rec in todo.items()}
            for job in as_completed(jobs):
                short_id = jobs[job]
                try:
                    count, elapsed = job.result()
                except Exception as exc:
                    failures += 1
                    print(f"[FAILED] {ds}/{short_id}: {type(exc).__name__}: {exc}",
                          file=sys.stderr, flush=True)
                else:
                    successes += 1
                    print(f"[OK] {ds}/{short_id}: {count} slots, {elapsed:.1f}s", flush=True)

    print(f"Built {successes} Wikis. Skipped {skipped} projects. Failures: {failures}.")
    if failures:
        print("Fix the errors and resume without --rebuild to retry failed and missing files.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
