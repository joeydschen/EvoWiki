"""Offline protocol tests. All model responses are synthetic."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("method", "run", "data")]
from common import data_loader, index_cache, io_utils, llm_api, metrics, wiki_store
from EvoWiki.method import EvoWikiMethod, Wiki, _parse_answer, _parse_updates
from prepare_crossmeet import build_records
import aggregate_results as agg
import run_experiment as runner


def update(value, op="add", life="Active", attr="budget", evidence=None):
    return dict(entity="Launch", attribute=attr, operation=op, lifecycle=life,
                value=value, evidence=evidence or value)


def project():
    return dict(project_id="P1",
                blueprint={"meetings": [{"idx": 1, "date": "2025-01-05"},
                                        {"idx": 2, "date": "2025-02-14"}]},
                meetings=[{"idx": 1, "dialogue": "Private raw start. Budget is 3000."},
                          {"idx": 2, "dialogue": "Final budget is 5000. Private raw end."}],
                qa=[{"qid": "Q01", "question": "What is the final budget?",
                     "answer": "5000", "evidence": ["gold-only"]}])


class States(unittest.TestCase):
    def test_independent_slots_conflict_supplement_and_history(self):
        w = Wiki()
        old = w.apply_update(update("3000"), 1, "Budget 3000")
        owner = w.apply_update(update("A", attr="owner"), 1, "A")
        pending = w.apply_update(update("4000", "conflict"), 2, "4000")
        self.assertEqual(w.by_id[pending]["lifecycle"], "Pending")
        self.assertEqual(w.apply_update(update("tax included", "supplement"), 3,
                                        "tax included"), old)
        self.assertFalse(w.active("Launch", "budget", at=2)["supplements"])
        self.assertEqual(w.active("Launch", "budget", at=3)["supplements"][0]["meeting"], 3)
        revised = w.apply_update(update("4500", "modify"), 4, "4500")
        final = w.apply_update(update("5000", "override"), 5, "5000")
        self.assertEqual(w.active("Launch", "owner")["state_id"], owner)
        self.assertEqual(w.active("Launch", "budget")["state_id"], final)
        self.assertEqual(w.by_id[old]["valid_until"], 4)
        self.assertEqual(w.by_id[old]["lifecycle"], "Overturned")
        self.assertEqual(w.active("Launch", "budget", at=4)["state_id"], revised)
        self.assertEqual(w.active("Launch", "budget", at=3)["state_id"], old)
        self.assertIsNone(w.active("Launch", "budget", at=0))
        self.assertEqual(w.trace([final])["version_edges"],
                         [{"new": final, "old": revised}, {"new": revised, "old": old}])
        self.assertTrue(wiki_store._valid_wiki(w.to_dict(), 5))
        self.assertEqual(w.trace([final]), Wiki.from_dict(w.to_dict()).trace([final]))

    def test_pending_does_not_overwrite(self):
        w = Wiki()
        w.apply_update(update("1000", life="Pending"), 1, "1000")
        self.assertIsNone(w.active("Launch", "budget"))
        current = w.apply_update(update("2000"), 2, "2000")
        w.apply_update(update("3000", "modify", "Pending"), 3, "3000")
        self.assertEqual(w.active("Launch", "budget")["state_id"], current)
        with self.assertRaises(ValueError):
            w.apply_update(update("4000"), 4, "4000")
        with self.assertRaises(ValueError):
            w.apply_update(update("4000", "modify"), 1, "4000")
        self.assertEqual(w.active("Launch", "budget")["state_id"], current)

    def test_exact_provenance_including_multiline_unicode(self):
        w = Wiki()
        dialogue = "会议中：预算\n  已批准，共计五千。"
        sid = w.apply_update(update("5000", evidence=["预算 已批准", "五千"]), 1, dialogue)
        spans = w.by_id[sid]["spans"]
        self.assertEqual(spans[0]["text"], "预算\n  已批准")
        for span in spans:
            self.assertEqual(dialogue[span["start"]:span["end"]], span["text"])
        with self.assertRaises(ValueError):
            w.apply_update(update("made up", "override"), 2, dialogue)
        with self.assertRaises(ValueError):
            w.apply_update(update("五千", life="Overturned"), 2, dialogue)
        self.assertEqual(len(w.by_id), 1)

    def test_reject_malformed_output_and_unknown_ids(self):
        w = Wiki()
        for output in ('{}', '{"updates":null}', '{"updates":[{}', '[]'):
            with self.assertRaises(ValueError):
                _parse_updates(output)
        for ids in ([], ["S999999"], None):
            with self.assertRaises(ValueError):
                _parse_answer(json.dumps(dict(answer="5000", supporting_state_ids=ids)), w)
        self.assertEqual(_parse_answer('{"answer":"Unanswerable","supporting_state_ids":[]}', w),
                         ("Unanswerable", []))

    def test_bad_dates_and_duplicate_ids(self):
        p = project()
        p["blueprint"]["meetings"][1]["date"] = "2024-12-01"
        with self.assertRaises(ValueError):
            build_records([p], "EN")
        p = project()
        p["qa"] *= 2
        with self.assertRaises(ValueError):
            build_records([p], "EN")


class Pipeline(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.builder = "deepseek-v4"
        self.judge = "gemini-3.1-pro"
        self.rec = build_records([project()], "EN")[0]
        self.ds = self.rec["dataset"]
        self.args = self.rec["context"], self.builder, self.ds
        self.method = EvoWikiMethod()
        index_cache.clear()
        self.addCleanup(index_cache.clear)
        for cm in (patch.dict(llm_api.MODEL_REGISTRY),
                   patch.object(wiki_store, "STORE_DIR", temp.name + "/wikis"),
                   patch.object(io_utils, "RESULT_ROOT", temp.name + "/results"),
                   patch.object(llm_api.requests, "post", side_effect=AssertionError("Offline test")),
                   patch.object(llm_api.time, "sleep", return_value=None)):
            cm.start()
            self.addCleanup(cm.stop)
        for key in (self.builder, self.judge):
            llm_api.register_model(key, key, base_url="https://example.invalid/v1", ctx_tokens=262144)
        self.calls = [json.dumps({"updates": [update("3000")]}),
                      json.dumps({"updates": [update("5000", "override")]})]
        self.reply = '{"answer":"5000","supporting_state_ids":["S000002"]}'

    def build(self):
        with patch.object(llm_api, "simple_chat", side_effect=self.calls) as chat:
            self.method.build_wiki_to_store(self.rec, self.builder)
        self.assertEqual(chat.call_count, 2)
        first, second = [c.args[1] for c in chat.call_args_list]
        self.assertNotIn("2025-02-14", first)
        self.assertNotIn("5000", first)
        self.assertIn("3000", second)
        self.assertNotIn("Private raw start", second)
        self.assertNotIn("gold-only", first + second)
        self.assertNotIn(self.rec["question"], first + second)
        index_cache.clear()

    def test_reader_isolation_trace_and_score(self):
        self.build()
        args = ("EvoWiki", self.ds, self.builder)
        key = (*args[:2], self.builder + ".demo")
        with patch.object(data_loader, "load_dataset", return_value=[self.rec]), \
                patch.object(llm_api, "simple_chat", side_effect=[
                    (self.reply, {}), "bad grade", "{}", '{"correct":1}']) as chat, \
                redirect_stdout(StringIO()):
            def read():
                return runner.run_triple(*args, tag="demo", limit=1, workers=1)

            def judge():
                return runner.judge_triple(*args, tag="demo", workers=1)

            self.assertEqual(read()["n_scored"], 1)
            prompt = chat.call_args_list[0].args[1]
            self.assertIn("S000001", prompt)
            self.assertIn("S000002", prompt)
            self.assertNotIn("Private raw", prompt)
            self.assertNotIn("gold-only", prompt)
            row, = io_utils.load_preds(*key)
            self.assertEqual(row["prediction"], "5000")
            self.assertEqual(row["supporting_state_ids"], ["S000002"])
            self.assertEqual(row["trace"]["version_edges"], [{"new": "S000002", "old": "S000001"}])
            self.assertIsNone(judge())
            self.assertEqual(io_utils.load_metrics(*key)["judge_missing"], 1)
            self.assertIsNone(judge())
            info = io_utils.load_metrics(*key)
            self.assertEqual(info["judge_acc_partial"], 1)
            self.assertFalse(info["judge_complete"])
            self.assertNotIn("S000002", chat.call_args_list[-1].args[1])
            self.assertIn("Model prediction: 5000", chat.call_args_list[-1].args[1])
            read()
            judge()
            self.assertEqual(chat.call_count, 4)

    def test_failed_wiki_cannot_be_read(self):
        with patch.object(llm_api, "simple_chat", side_effect=[self.calls[0], "invalid"]) as chat:
            with self.assertRaises(RuntimeError):
                self.method.build_wiki_to_store(self.rec, self.builder)
            self.assertEqual(wiki_store.status(*self.args), "failed")
            with self.assertRaises(RuntimeError):
                self.method.answer(self.rec, self.builder)
            self.assertEqual(chat.call_count, 2)
        self.build()
        self.assertEqual(wiki_store.status(*self.args), "ok")

    def test_stale_or_corrupt_cache_is_rejected(self):
        self.build()
        self.assertIsNone(wiki_store.load_dict(*self.args, build_config={"protocol": 1}))
        path = Path(wiki_store.wiki_path(*self.args))
        payload = json.loads(path.read_text(encoding="utf-8"))
        versions = next(iter(payload["wiki"]["entities"].values()))
        versions[1]["replaces"] = []
        payload["wiki_sha256"] = wiki_store.wiki_fingerprint(payload["wiki"])
        path.write_text(json.dumps(payload), encoding="utf-8")
        self.assertIsNone(wiki_store.load_dict(*self.args))

    def test_context_overflow_never_drops_cards(self):
        self.build()
        with patch.object(llm_api, "model_ctx_tokens", return_value=16), \
                patch.object(llm_api, "simple_chat") as chat:
            with self.assertRaisesRegex(ValueError, "complete Wiki"):
                self.method.answer(self.rec, self.builder)
            chat.assert_not_called()

    def test_abstention_is_distinct_from_a_failed_call(self):
        summary = runner._summary({}, {"Q01": self.rec},
                                  {"Q01": {"prediction": "Unanswerable", "wiki_id": "a"}})
        self.assertEqual(summary["abstention_rate"], 1)
        self.assertIsNone(runner._summary({}, {"Q01": self.rec}, {})["abstention_rate"])
        with patch.object(llm_api, "simple_chat", side_effect=['{"correct":1}', '{"correct":0}']):
            score = metrics.judge_answer("question", ["answer"], "Unanswerable")
            self.assertEqual(score["correct"], 0)

    def test_truncated_response_is_an_error(self):
        response = SimpleNamespace(status_code=200, json=lambda: {
            "choices": [{"finish_reason": "length", "message": {"content": "{}"}}]})
        with patch.object(llm_api.requests, "post", return_value=response):
            with self.assertRaises(llm_api.LLMError):
                llm_api.simple_chat(self.builder, "test", retries=1)


class Scores(unittest.TestCase):
    def test_invalid_grades_are_not_zeros(self):
        for grade in [True, "1", 0.25, 2, None]:
            with self.assertRaises(ValueError):
                metrics._parse_grade(json.dumps({"correct": grade}))
        for grade in (0, 0.5, 1):
            self.assertEqual(metrics._parse_grade(json.dumps({"correct": grade}))["correct"], grade)

    def test_fixed_wiki_and_five_full_runs_required(self):
        rows = [dict(method="EvoWiki", dataset=ds, reader_model="reader", tag=tag,
                     model="reader." + tag, build_model="b", judge_model="j",
                     config_fingerprint="shared", eval_fingerprint=ds, wiki_fingerprint=ds,
                     is_full_dataset=True, dataset_size=2000, judge_complete=True,
                     judge_expected=2000, judge_n=2000, judge_score_sum=score,
                     judge_acc=score/2000)
                for ds, score in zip(agg.DATASET_ORDER, (1250, 1000)) for tag in agg.TAGS]
        self.assertEqual([r["judge_acc"] for r in agg.five_run_summary(rows)],
                         [0.625, 0.5, 0.5625])
        other = [dict(row, reader_model="other", model="other." + row["tag"],
                      wiki_fingerprint="other Wiki") for row in rows]
        self.assertTrue(all(r["judge_acc"] is None for r in agg.five_run_summary(rows + other)))
        for change in ({"wiki_fingerprint": "changed"}, {"limit": 5}, {"judge_n": 1999},
                       {"config_fingerprint": "other"}, {"eval_fingerprint": "other"}):
            dirty = deepcopy(rows)
            dirty[0].update(change)
            self.assertIsNone(agg.five_run_summary(dirty)[-1]["judge_acc"])
        self.assertIsNone(agg.five_run_summary(rows[:-1])[-1]["judge_acc"])
        self.assertIsNone(agg.five_run_summary(rows + rows[:1])[-1]["judge_acc"])


if __name__ == "__main__":
    unittest.main()
