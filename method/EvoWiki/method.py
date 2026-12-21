"""EvoWiki core. Incremental, chronological Build and evidence-linked Wiki-only Read."""
import datetime
import hashlib
import json
import re
import sys
from copy import deepcopy

from common import index_cache, llm_api, wiki_store
from common.base_method import BaseMethod, split_context_units
from . import dataset_prompts

# The Builder produces one set of atomic deltas per meeting. No query, reference
# answer, blueprint facts, future transcript or retrieved document is used.
BUILD_PROMPT = '''You maintain a structured project Wiki incrementally across meetings. Use ONLY the CURRENT Wiki snapshot, which contains information from earlier meetings, and THIS meeting. Never use or infer information from future meetings.

OBJECTIVE - HIGH-RECALL, EVIDENCE-GROUNDED WRITING. The downstream reader uses only the resulting Wiki and never accesses the raw transcript. Capture every decision-relevant fact that is explicitly supported by this meeting, while keeping updates atomic and avoiding unsupported inference.

Capture both:
A) Evolving topics: distinguish Proposal -> Debate -> Resolution and record the meeting's resolved end state. An unresolved proposal must remain Pending.
B) Standing facts: people and roles; dates, deadlines, milestones, and schedule changes; exact metrics, thresholds, budgets, quantities, and versions; scope decisions; dependencies, blockers, risks, open questions, and action items.

Preserve all names, dates, numbers, conditions, and list items exactly. Represent each distinct fact with a canonical entity and a canonical attribute or relation. Reuse the same entity-attribute pair for later versions of the fact, and never merge unrelated facts. Do not modify or remove entities that are not mentioned in this meeting.

TIME ALIGNMENT. Use {time_ctx} to resolve relative temporal expressions into explicit dates or meeting-relative intervals. Store the resolved interpretation in the value and preserve the original expression in the evidence. If temporal grounding remains ambiguous, do not guess; emit Pending with Low confidence.

WRITE-TIME COREFERENCE AND ROUTING. Resolve vague references such as "that framework," "the previous plan," and role titles against the CURRENT Wiki index. If a reference matches an existing topic, reuse its exact canonical entity and attribute or relation; create a new pair only when the fact is genuinely new.

Classify each supported update:
- add: a new topic, fact, or decision with no prior version;
- modify: a resolved revision whose core conclusion remains compatible;
- override: a resolved replacement, reversal, or cancellation of the current state;
- conflict: a contradiction for which this meeting reaches no resolution;
- supplement: additive detail that does not change or invalidate the current conclusion.

LIFECYCLE RULES.
- Emit Active for a resolved current update.
- Emit Pending for an unresolved proposal, question, or conflict.
- Never label a newly extracted update Overturned. This label is assigned only by the overwrite routine to an earlier Active version.
- A modify or override update must contain the complete new end state. The overwrite routine then closes the prior Active version, marks it Overturned, and appends this update as the new Active version.
- If a fact is explicitly cancelled or terminated without a replacement, emit an override whose new Active value states that cancellation or termination; the overwrite routine marks the preceding version Overturned.
- A conflict must not replace the existing active version. A supplement must be merged into that version or routed to a distinct non-conflicting slot; it must not create a competing Active version for the same entity-attribute topic.

Use the same entity and attribute strings as the index when updating a slot.
Use one verbatim quote per update, or a JSON array of verbatim quotes from the
current transcript. Include no invented ellipses, translations or summary text
inside quotes. For each slot emit at most one resolved end state in this meeting.
Return STRICT JSON only:
{{"updates": [
  {{"entity": "canonical entity name (reuse existing if coreferent)",
    "attribute": "canonical attribute or relation name",
    "operation": "add|modify|override|conflict|supplement",
    "value": "self-contained end-state or pending issue; preserve all supported names, dates, numbers, quantities, conditions, and list items",
    "lifecycle": "Active|Pending",
    "owner": "responsible person if mentioned else ''",
    "confidence": "High|Low",
    "evidence": "verbatim supporting quote(s) from THIS meeting; include enough text to preserve the complete supported fact"}}
]}}

If THIS meeting contains no supported update, return {{"updates": []}}.

Time context: {time_ctx}

CURRENT Wiki index (entity + attribute/relation : latest state) [from meetings < {midx}]:
{wiki}

THIS meeting (#{midx}):
"""{meeting}"""'''


_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MON_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))

_RE_ISO = re.compile(r"(\d{4})\s*[-/]\s*(\d{1,2})\s*[-/]\s*(\d{1,2})")
_RE_ZH_Y = re.compile(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?")
_RE_ZH = re.compile(r"(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_RE_EN_Y = re.compile(r"\b(" + _MON_RE + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})", re.I)
_RE_EN = re.compile(r"\b(" + _MON_RE + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b", re.I)


def _safe_date(y, mo, d):
    try:
        return datetime.date(int(y), int(mo), int(d))
    except Exception:
        return None


def _find_year(text: str):
    """First year in the current meeting, used as a local default
    when the header states only a month/day (e.g. '今天是6月10日')."""
    m = re.search(r"\b(20\d{2}|19\d{2})\b", text)
    return int(m.group(1)) if m else None


def _extract_date(text: str, default_year=None):
    """Parse a meeting's date from its head. Supports ISO (2025-06-10),
    Chinese (2025年6月10日 AND year-less 6月10日) and English (June 10th, 2025
    AND year-less 'June 10'). When the year is missing, fall back to
    default_year from the current prefix so intra-project day-deltas
    still compute correctly instead of degrading to ordinal-only time."""
    head = text[:1500]  # date usually announced near a meeting's start
    m = _RE_ISO.search(head)
    if m:
        return _safe_date(*m.groups())
    m = _RE_ZH_Y.search(head)
    if m:
        return _safe_date(*m.groups())
    m = _RE_EN_Y.search(head)
    if m:
        return _safe_date(m.group(3), _MONTHS[m.group(1).lower()], m.group(2))
    if default_year:
        m = _RE_ZH.search(head)
        if m:
            return _safe_date(default_year, m.group(1), m.group(2))
        m = _RE_EN.search(head)
        if m:
            return _safe_date(default_year, _MONTHS[m.group(1).lower()], m.group(2))
    return None


def _time_context(cur_date, prev_date, midx):
    if cur_date is None:
        return f"Meeting #{midx} (no absolute date found; ordinal time only)."
    s = f"Meeting #{midx}: {cur_date.isoformat()}"
    if prev_date is not None:
        delta = (cur_date - prev_date).days
        s += f", {delta:+d} days since previous meeting"
    return s


def _json_object(raw):
    """Accept a single object, optionally fenced. Never salvage partial deltas."""
    if not isinstance(raw, str):
        raise ValueError("Expected a JSON response")
    body = raw.strip()
    fence = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', body, re.S | re.I)
    try:
        obj = json.loads(fence.group(1) if fence else body)
    except ValueError as exc:
        raise ValueError("Malformed JSON response") from exc
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    return obj


def _parse_updates(raw):
    updates = _json_object(raw).get("updates")
    if not isinstance(updates, list) or not all(isinstance(x, dict) for x in updates):
        raise ValueError("Builder did not return an updates array")
    return updates


def _field(update, name):
    val = update.get(name)
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Missing or invalid {name}")
    return val.strip()


def _anchors(evidence, transcript):
    """Zero-based, half-open Python character spans in the source dialogue."""
    quotes = evidence if isinstance(evidence, list) else [evidence]
    if not quotes:
        raise ValueError("Missing evidence")
    spans = []
    for quote in quotes:
        if not isinstance(quote, str) or not quote.strip():
            raise ValueError("Expected a nonempty verbatim evidence span")
        quote = quote.strip()
        start = transcript.find(quote)
        if start < 0:
            # Allow line wrapping, but always save the exact original substring.
            match = re.search(r"\s+".join(map(re.escape, quote.split())), transcript)
            if not match:
                raise ValueError("Evidence could not be located in the current dialogue")
            start, end = match.span()
        else:
            end = start + len(quote)
        spans.append({"start": start, "end": end, "text": transcript[start:end]})
    return spans


class Wiki:
    """Project-local state IDs, with independent histories for each (entity, attribute)."""

    def __init__(self):
        self.entities = {}
        self.by_id = {}
        self._last_meeting = 0
        self.build_failed_units = []
        self.build_total_units = 0

    @staticmethod
    def slot(entity, attribute):
        # JSON arrays avoid ambiguous compound keys when labels contain punctuation.
        return json.dumps([entity.strip(), attribute.strip()], ensure_ascii=False,
                          separators=(",", ":"))

    def active(self, entity, attribute, at=None):
        """Return the version valid at the end of meeting 'at', or the current one."""
        chain = self.entities.get(self.slot(entity, attribute), [])
        for v in reversed(chain):
            if v["lifecycle"] == "Pending":
                continue
            if at is None:
                if v["lifecycle"] == "Active":
                    return v
            elif v["meeting"] <= at and ("valid_until" not in v or at < v["valid_until"]):
                snapshot = deepcopy(v)
                snapshot.pop("valid_until", None)
                snapshot["lifecycle"] = "Active"
                snapshot["supplements"] = [d for d in v["supplements"] if d["meeting"] <= at]
                return snapshot
        return None

    def apply_update(self, u, midx, transcript, meeting_date=None):
        """Apply an atomic fact. Pending records cannot close a resolved interval."""
        entity, attr = _field(u, "entity"), _field(u, "attribute")
        op, life = _field(u, "operation"), _field(u, "lifecycle")
        if op not in {"add", "modify", "override", "conflict", "supplement"}:
            raise ValueError("Unknown update operation")
        if life not in {"Active", "Pending"}:
            raise ValueError("Only the overwrite protocol may retire a state")
        if op == "conflict":
            life = "Pending"
        confidence = u.get("confidence", "High")
        owner = u.get("owner") or ""
        if confidence not in ("High", "Low") or not isinstance(owner, str):
            raise ValueError("Invalid confidence or owner")
        spans = _anchors(u.get("evidence"), transcript)
        fact = dict(meeting=midx, value=_field(u, "value"), operation=op,
                    owner=owner.strip(), confidence=confidence, spans=spans,
                    evidence="\n".join(s["text"] for s in spans))
        if meeting_date is not None:
            fact["meeting_date"] = meeting_date.isoformat()
        if type(midx) is not int or midx < 1:
            raise ValueError("Meeting numbers start at one")
        key = self.slot(entity, attr)
        if midx < self._last_meeting:
            raise ValueError("Updates must be chronological")
        current = self.active(entity, attr)
        if current and life == "Active":
            if op == "supplement":
                # Keep separate dates and provenance for additive details.
                self._last_meeting = midx
                current["supplements"].append(fact)
                return current["state_id"]
            if op not in {"modify", "override"}:
                raise ValueError("A new add cannot overwrite an Active slot")
            if current["meeting"] == midx:
                raise ValueError("Expected only one resolved end state per slot per meeting")
        self._last_meeting = midx
        chain = self.entities.setdefault(key, [])
        replaces = []
        if life == "Active" and current:
            current["lifecycle"] = "Overturned"
            current["valid_until"] = midx
            replaces.append(current["state_id"])
        sid = f"S{len(self.by_id)+1:06d}"
        v = dict(fact, entity=entity, attribute=attr, lifecycle=life,
                 state_id=sid, replaces=replaces, supplements=[])
        chain.append(v)
        self.by_id[sid] = v
        return sid

    def names(self):
        return list(self.entities)

    def compact_index(self):
        """Prior knowledge for the Builder. Distinguish current and pending."""
        rows = []
        for chain in self.entities.values():
            active = next((v for v in reversed(chain) if v["lifecycle"] == "Active"), None)
            for v in chain:
                if v is not active and v["lifecycle"] != "Pending":
                    continue
                label = [v["entity"], v["attribute"]]
                details = "".join(f" | m{x['meeting']}: {x['value']}" for x in v["supplements"])
                rows.append(f"{json.dumps(label, ensure_ascii=False)} "
                            f"[{v['lifecycle']} m{v['meeting']}]: {v['value']}{details}")
        return "\n".join(rows) or "(empty)"

    def card(self, key):
        """All versions and their evidence. Offsets are available in trace metadata."""
        rows = ["### Entity, attribute: " + key]
        for v in self.entities[key]:
            data = {k: x for k, x in v.items()
                    if k not in {"entity", "attribute", "spans", "supplements"}}
            if v["supplements"]:
                data["supplements"] = [{k: x for k, x in d.items() if k != "spans"}
                                       for d in v["supplements"]]
            rows.append(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        return "\n".join(rows)

    def trace(self, ids):
        """Resolve selected IDs and the predecessor edges needed for an audit."""
        states, edges = [], []
        visited = set()
        stack = list(reversed(ids))
        while stack:
            sid = stack.pop()
            if sid in visited:
                continue
            if sid not in self.by_id:
                raise ValueError("Reader referenced an unknown state ID")
            visited.add(sid)
            v = self.by_id[sid]
            states.append(v)
            for prev in v["replaces"]:
                edges.append({"new": sid, "old": prev})
                stack.append(prev)
        return {"states": states, "version_edges": edges}

    def to_dict(self):
        return {"entities": self.entities}

    @classmethod
    def from_dict(cls, data):
        w = cls()
        w.entities = data["entities"]
        for chain in w.entities.values():
            for v in chain:
                w.by_id[v["state_id"]] = v
                w._last_meeting = max([w._last_meeting, v["meeting"]]
                                      + [d["meeting"] for d in v["supplements"]])
        return w


def _parse_answer(raw, wiki):
    obj = _json_object(raw)
    answer = _field(obj, "answer")
    ids = obj.get("supporting_state_ids")
    if not isinstance(ids, list) or any(not isinstance(s, str) or s not in wiki.by_id for s in ids):
        raise ValueError("Invalid or absent supporting_state_ids")
    ids = list(dict.fromkeys(ids))
    if answer.casefold() == "unanswerable":
        if ids:
            raise ValueError("An abstention must have no supporting states")
        answer = "Unanswerable"
    elif not ids:
        raise ValueError("A substantive answer requires at least one supporting state")
    return answer, ids


class EvoWikiMethod(BaseMethod):
    name = "EvoWiki"

    def __init__(self, build_model="deepseek-v4", build_max_tokens=8000,
                 max_tokens=1024, use_store=True, build_verbose=False):
        super().__init__()
        self.build_model = build_model
        self.build_max_tokens = build_max_tokens
        self.max_tokens = max_tokens
        self.use_store = use_store
        self.build_verbose = build_verbose

    def build_config(self):
        return {"protocol": 2, "prompt": hashlib.sha256(BUILD_PROMPT.encode()).hexdigest(),
                "max_tokens": self.build_max_tokens, "temperature": 0.0}

    def _build(self, record, model_key, log_tag=None):
        """Each meeting sees only its dated transcript and the prior index."""
        units = split_context_units(record)
        if not units:
            raise ValueError("Empty project transcript")
        builder = self.build_model or model_key
        wiki = Wiki()
        wiki.build_total_units = len(units)
        prev = None
        for u in units:
            midx, text = u["idx"], u["text"]
            try:
                date = _extract_date(text, prev.year if prev else _find_year(text))
                if date and prev and date < prev:
                    raise ValueError("Out-of-order meeting dates")
                prompt = BUILD_PROMPT.format(time_ctx=_time_context(date, prev, midx),
                                             wiki=wiki.compact_index(), midx=midx, meeting=text)
                if llm_api.estimate_tokens(prompt) + self.build_max_tokens > llm_api.model_ctx_tokens(builder):
                    raise ValueError("Builder window too small for the entire meeting")
                raw = llm_api.simple_chat(builder, prompt, max_tokens=self.build_max_tokens,
                                          temperature=0.0, retries=4)
                updates = _parse_updates(raw)
                # CrossMeet offsets refer to dialogue, excluding the generated header.
                dialogue = re.sub(r"\A={3,}\s*Meeting\s*\d+[^\n=]*={3,}\n", "", text, count=1)
                for update in updates:
                    wiki.apply_update(update, midx, dialogue, meeting_date=date)
                prev = date or prev
                if self.build_verbose:
                    print(f"[Build {log_tag or ''}] meeting {midx}/{len(units)}, "
                          f"{len(updates)} updates", file=sys.stderr, flush=True)
            except Exception as exc:
                wiki.build_failed_units.append(midx)
                if self.use_store:
                    self._save(record, builder, wiki)
                raise RuntimeError(f"Builder failed at meeting {midx}: {exc}") from exc
        return wiki

    def _save(self, record, builder, wiki):
        wiki_store.save(record["context"], builder, wiki, dataset=record["dataset"],
                        failed_units=wiki.build_failed_units, total_units=wiki.build_total_units,
                        build_config=self.build_config())

    def get_wiki(self, record, model_key, force_rebuild=False, log_tag=None, allow_build=True):
        """Read can only load a completed Wiki. Build may also create one."""
        context, dataset = record["context"], record["dataset"]
        builder = self.build_model or model_key
        config = self.build_config()
        fp = wiki_store.build_fingerprint(builder, config)
        tag = f"EvoWiki::{dataset}::{fp}::{self.use_store}"

        def load_or_build():
            if self.use_store and not force_rebuild:
                data = wiki_store.load_dict(context, builder, dataset, build_config=config)
                if data is not None:
                    return Wiki.from_dict(data)
            if not allow_build:
                raise RuntimeError("No matching complete Wiki. Run run/build_wiki.py for this project first.")
            if not llm_api.is_enabled(builder):
                raise ValueError(f"Configure the Builder '{builder}' to verify or create this Wiki")
            w = self._build(record, model_key, log_tag=log_tag)
            if self.use_store:
                self._save(record, builder, w)
            return w

        return index_cache.get_or_build(context, tag, load_or_build, force_rebuild=force_rebuild)

    def build_wiki_to_store(self, record, model_key, force_rebuild=True, log_tag=None):
        return self.get_wiki(record, model_key, force_rebuild=force_rebuild, log_tag=log_tag)

    def answer(self, record, model_key):
        """Only the Wiki and question enter the Reader. Scoring uses answer text."""
        wiki = self.get_wiki(record, model_key, allow_build=False)
        cards = "\n\n".join(wiki.card(key) for key in wiki.names()) or "(empty Wiki)"
        prompt = dataset_prompts.get_prompt(record["dataset"]).format(
            cards=cards, question=record["question"])
        if llm_api.estimate_tokens(prompt) + self.max_tokens + 256 > llm_api.model_ctx_tokens(model_key):
            raise ValueError("Reader window too small for the complete Wiki. No cards were dropped.")
        raw, usage = llm_api.simple_chat(model_key, prompt, max_tokens=self.max_tokens,
                                         temperature=0.0, return_usage=True)
        answer, ids = _parse_answer(raw, wiki)
        return self._wrap(answer, usage, wiki_id=wiki_store.wiki_fingerprint(wiki),
                          supporting_state_ids=ids, trace=wiki.trace(ids),
                          n_slots=len(wiki.entities), retrieval_free=True, read_path_isolation=True)


def get_method(**kw):
    return EvoWikiMethod(**kw)
