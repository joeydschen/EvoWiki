# -*- coding: utf-8 -*-
"""Judge Accuracy is the primary metric. String scores are diagnostics.

Accuracy class (string-based, model-free):
  - Exact Match (EM)        : normalized exact equality vs any gold answer
  - token F1                : max token-overlap F1 vs gold answers
  - cover_em (acc)          : whether any gold answer is a substring of pred
                              (a.k.a. "answer recall" / overall correctness)
  - unanswerable handling   : if gold is empty (unanswerable), reward abstention

LLM-as-judge (open-ended, optional, model-based):
  - judge_answer()          : strong model GRADES correctness in {0, 0.5, 1}
                              (0.5 = open-ended/multi-part answer that is
                              factually correct but incomplete; objective
                              single-fact questions stay 0/1) plus 1-5 diagnostic
                              scores for accuracy/completeness/factuality.

The string metrics follow the SQuAD / multi-hop QA normalization convention.
"""
import re
import json
import string
import unicodedata


# ============================================================
# Normalization (SQuAD-style, extended for Chinese)
# ============================================================
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT_TABLE = {ord(c): " " for c in string.punctuation}
# common Chinese punctuation
_ZH_PUNCT = "，。、；：？！“”‘’（）《》〈〉【】「」…—·"
for _c in _ZH_PUNCT:
    _PUNCT_TABLE[ord(_c)] = " "


def normalize_answer(s: str) -> str:
    """Lowercase, strip punctuation/articles/extra whitespace. Works for zh+en."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    s = s.lower()
    s = s.translate(_PUNCT_TABLE)
    s = _ARTICLES.sub(" ", s)
    s = " ".join(s.split())
    return s


def _tokenize(s: str) -> list:
    """Token list for F1. For CJK, fall back to per-character tokens mixed with
    ascii word tokens, so Chinese answers get meaningful overlap."""
    norm = normalize_answer(s)
    if not norm:
        return []
    tokens = []
    for tok in norm.split():
        if re.search(r"[\u4e00-\u9fff]", tok):
            # split CJK runs into characters, keep ascii chunks whole
            buf = ""
            for ch in tok:
                if "\u4e00" <= ch <= "\u9fff":
                    if buf:
                        tokens.append(buf); buf = ""
                    tokens.append(ch)
                else:
                    buf += ch
            if buf:
                tokens.append(buf)
        else:
            tokens.append(tok)
    return tokens


# ============================================================
# Core string metrics (vs a list of gold answers)
# ============================================================
def exact_match(pred: str, golds: list) -> float:
    p = normalize_answer(pred)
    return 1.0 if any(p == normalize_answer(g) for g in golds) else 0.0


def token_f1(pred: str, golds: list) -> float:
    pred_toks = _tokenize(pred)
    best = 0.0
    for g in golds:
        gold_toks = _tokenize(g)
        if not pred_toks and not gold_toks:
            best = max(best, 1.0); continue
        if not pred_toks or not gold_toks:
            continue
        common = {}
        for t in pred_toks:
            common[t] = min(pred_toks.count(t), gold_toks.count(t))
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = num_same / len(pred_toks)
        recall = num_same / len(gold_toks)
        f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best


def cover_em(pred: str, golds: list) -> float:
    """Whether any normalized gold answer is contained in normalized pred.
    Robust 'overall correctness' for verbose answers."""
    p = normalize_answer(pred)
    for g in golds:
        ng = normalize_answer(g)
        if ng and ng in p:
            return 1.0
    return 0.0


def score_record(pred: str, record: dict) -> dict:
    """Compute all string metrics for one prediction against one gold record.
    Handles unanswerable items (empty gold)."""
    golds = record.get("answers", []) or []
    is_answerable = record.get("is_answerable", True)

    if not is_answerable or len(golds) == 0:
        # reward abstention: pred says it cannot answer
        p = normalize_answer(pred)
        abstain_kw = ["unanswerable", "cannot answer", "not answerable",
                      "no answer", "insufficient", "无法回答", "不能回答", "无法确定"]
        correct = 1.0 if any(k in p for k in abstain_kw) or p == "" else 0.0
        return {"em": correct, "f1": correct, "cover_em": correct,
                "is_unanswerable": True}

    return {
        "em": exact_match(pred, golds),
        "f1": token_f1(pred, golds),
        "cover_em": cover_em(pred, golds),
        "is_unanswerable": False,
    }


def aggregate(scored: list) -> dict:
    """Aggregate a list of per-record metric dicts into corpus-level means."""
    if not scored:
        return {"n": 0, "em": 0.0, "f1": 0.0, "cover_em": 0.0}
    n = len(scored)
    return {
        "n": n,
        "em": round(sum(s["em"] for s in scored) / n, 4),
        "f1": round(sum(s["f1"] for s in scored) / n, 4),
        "cover_em": round(sum(s["cover_em"] for s in scored) / n, 4),
    }


def aggregate_by_type(records: list, scored: list) -> dict:
    """Per question_type breakdown (e.g. factual_consistency / timeline / multihop)."""
    buckets = {}
    for rec, sc in zip(records, scored):
        qt = rec.get("question_type") or "unknown"
        buckets.setdefault(qt, []).append(sc)
    return {qt: aggregate(v) for qt, v in buckets.items()}


# ============================================================
# LLM-as-judge (optional, for open-ended answers)
# ============================================================
JUDGE_PROMPT = """You are a strict QA grader. Given a question, the gold answer(s),
and a model's prediction, assign a GRADED correctness score.

Question: {question}
Gold answer(s): {golds}
Model prediction: {pred}

Scoring — the 'correct' field is GRADED (0, 0.5, or 1). There is NO external
label telling you whether a question is "objective" or "open-ended": YOU must
decide that yourself by inspecting the GOLD answer, using the boundary below.

- 1   = fully correct: factually right AND covers every required point of the
        gold answer.
- 0.5 = PARTIALLY correct. Award this ONLY when BOTH conditions hold:
        (1) the prediction has NO factual error and is clearly on the right
            track; AND
        (2) the gold answer is OPEN-ENDED — i.e. it decomposes into MULTIPLE
            distinct required points / stages / facets — and the prediction
            covers some of them but misses others (correct but incomplete).
        How to judge (2): look at whether the gold answer can be fully satisfied
        by a single indivisible fact, or whether it inherently enumerates
        several required pieces. If a single indivisible fact suffices (e.g. one
        name, number, yes/no, or date — examples, not an exhaustive list), the
        question is OBJECTIVE and must be scored 1 or 0, never 0.5. If the gold
        answer genuinely requires several distinct pieces to be complete, treat
        it as open-ended and 0.5 is allowed.
- 0   = incorrect: wrong, contradicts the gold, hallucinates, or does not answer.
        On these answerable questions, "Unanswerable" always scores 0.

Also rate three 1-5 diagnostic dimensions:
- accuracy: does it match the gold answer's facts?
- completeness: does it cover the full required answer?
- factuality: is it free of hallucinated/contradicting content?

Output one JSON object with numeric fields "correct", "accuracy",
"completeness" and "factuality". Do not include explanations."""


def valid_grade(value):
    """Accept only numeric grades admitted by the rubric, excluding booleans."""
    return type(value) in (float, int) and value in (0, 0.5, 1)


def _parse_grade(raw):
    # Accept a single fenced JSON object, but no free-form or ambiguous scores.
    s = raw.strip()
    fenced = re.fullmatch(r"\x60{3}(?:json)?\s*(.*?)\s*\x60{3}", s, flags=re.S | re.I)
    obj = json.loads(fenced.group(1) if fenced else s)
    if not isinstance(obj, dict) or not valid_grade(obj.get("correct")):
        raise ValueError("The judge must return a numeric 'correct' of 0, 0.5 or 1.")
    result = {"correct": float(obj["correct"])}
    for k in ("accuracy", "completeness", "factuality"):
        val = obj.get(k)
        result[k] = val if type(val) in (int, float) and 1 <= val <= 5 else None
    return result


def judge_answer(question: str, golds: list, pred: str,
                 judge_model: str = "gemini-3.1-pro") -> dict:
    """Grade the complete answer text only. A malformed grade is retryable."""
    from . import llm_api
    prompt = JUDGE_PROMPT.format(question=question, golds=" | ".join(golds), pred=pred)
    for attempt in range(2):
        raw = llm_api.simple_chat(judge_model, prompt, max_tokens=256, temperature=0.0)
        try:
            grade = _parse_grade(raw)
            if pred.strip().casefold() == "unanswerable" and grade["correct"] != 0:
                raise ValueError("Invalid grade for an abstention on an answerable question")
            return grade
        except ValueError as exc:
            if attempt:
                raise ValueError("No valid grade after two attempts") from exc
