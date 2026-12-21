"""Wiki-only prompts. Use the same answer/trace schema for both languages."""

DEFAULT_PROMPT = """You answer a question about a multi-meeting project using ONLY the structured Wiki below. Each entity-attribute pair lists its full version history (oldest -> latest): stable state ID, operation, resolved value, lifecycle (Active / Pending / Overturned), owner, confidence, and source meeting number.

Rules:
- A dated supplement belongs to its parent state from that meeting onward. Respect valid_until as an exclusive upper bound. A Pending proposal does not invalidate an Active decision.
- Use no information outside the Wiki and do not reconstruct missing content from general knowledge.
- For a current, final, or latest-state question, return the latest Active value. Never return a version later marked Overturned.
- For a question targeting a particular time or meeting, select the version valid at that point and do not apply later updates.
- For an evolution or history question, enumerate every semantically distinct recorded version in chronological order, including the latest one. Preserve whether a stage was unresolved, replaced, or final without exposing raw tags.
- For a multi-entity or multi-hop question, identify every relevant entity and combine their valid states; do not answer from a single entity when the question requires cross-entity evidence.
- Ground every claim in the recorded values and source meetings, and include the state ID of every Wiki record that directly supports the answer in supporting_state_ids. Include meeting identifiers in the surface answer only when the question requests them.
- Preserve dates, numbers and names EXACTLY as written in the Wiki.
- Give the shortest answer that remains complete.
- Return STRICT JSON only: {{"answer": "shortest complete answer text", "supporting_state_ids": ["state IDs directly supporting the answer"]}}. Do not copy bookkeeping fields or serialization tags into the answer field.
- If the Wiki genuinely lacks the answer, return {{"answer": "Unanswerable", "supporting_state_ids": []}}.

Project Wiki (full lifecycle):
{cards}

Question: {question}
Output:"""

_ZH_EXTENSION = """For a Chinese timeline or evolution question, consider all relevant facets across
entities (for example, scope, choice of technical approach and release status).
Answer in the language of the question. Keep the JSON keys and the literal
Unanswerable unchanged."""

DATASET_PROMPTS = {
    "CrossMeet-EN": DEFAULT_PROMPT,
    "CrossMeet-ZH": DEFAULT_PROMPT.replace(
        "Project Wiki (full lifecycle):",
        _ZH_EXTENSION + "\n\nProject Wiki (full lifecycle):"),
}


def get_prompt(dataset: str) -> str:
    return DATASET_PROMPTS.get(dataset, DEFAULT_PROMPT)
