"""Hand-written rules for E2E extraction, with no names or landmarks from the training rows.

Allowed labels and foods come from the task's schema, which the models also see in their prompt.
The rules were developed on the first 200 training rows.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

try:
    from scripts.lookup_baseline import predict_record
except ModuleNotFoundError:
    from lookup_baseline import predict_record

_CAP_WORD = r"[A-Z\u00C0-\u00DE][A-Za-z\u00C0-\u00FF]*(?:['’-][A-Za-z\u00C0-\u00FF]+)*"
_CAP_PHRASE_RE = re.compile(rf"\b{_CAP_WORD}(?:\s+(?:(?:by|of|and|&)\s+)?{_CAP_WORD})*\b")
_PROX_RE = re.compile(
    r"\b(?:close\s+to|next\s+to|across\s+from|near\s+to|near|beside|by|opposite)\s+"
    r"(?:(?-i:the|a|an)\s+)?",
    re.IGNORECASE,
)
_NAME_CUE_RE = re.compile(r"\b(?:called|named|names|known\s+as)\s+['\"]?", re.IGNORECASE)
_LABEL_FIELDS = ("eatType", "priceRange", "customerRating", "area")

_STOPWORDS = frozenset(
    {
        "a", "adult", "adults", "also", "although", "an", "and", "are", "at", "average", "best",
        "british", "burgers", "by", "center", "centre", "cheap", "cheaply", "check", "child",
        "children", "city", "close", "coffee", "considered", "customer", "customers", "dining",
        "does", "enjoy", "establishment", "expensive", "families", "family", "fast", "food",
        "for", "found", "friendly", "from", "get", "good", "has", "have", "high", "highly",
        "however", "if", "in", "inexpensive", "is", "it", "its", "it's", "kid", "kids", "located",
        "location", "looking", "low", "meal", "mid", "moderate", "moderately", "near", "next",
        "no", "non", "not", "offering", "on", "one", "place", "price", "priced", "prices",
        "providing", "pub", "range", "rated", "rating", "ratings", "restaurant", "river",
        "riverside", "sells", "serves", "serving", "shop", "situated", "some", "that", "that's",
        "the", "their", "there", "there's", "these", "they", "they're", "this", "though", "try",
        "venue", "very", "visit", "while", "with", "yes", "you", "you're",
    }
)


def _schema_enum(schema: Mapping[str, Any], field: str) -> tuple[str, ...]:
    prop = schema["properties"][field]
    if "enum" in prop:
        return tuple(prop["enum"])
    for branch in prop.get("anyOf", ()):
        if "enum" in branch:
            return tuple(branch["enum"])
    return ()


def _longest_enum(text_cf: str, values: tuple[str, ...]) -> str | None:
    hits = [v for v in values if v.casefold() in text_cf]
    return max(hits, key=len) if hits else None


def _trim_phrase(phrase: str, blocked: set[str]) -> str | None:
    words = phrase.split()
    while words and (words[0].casefold() in blocked or words[0].casefold() in _STOPWORDS):
        if words[0].casefold() == "the" and len(words) > 1 and words[1].casefold() not in blocked:
            break
        words.pop(0)
    while words and (words[-1].casefold() in blocked or words[-1].casefold() in _STOPWORDS):
        words.pop()
    cleaned = " ".join(words)
    if not cleaned or cleaned.casefold() in blocked or cleaned.casefold() in _STOPWORDS:
        return None
    return cleaned


def _find_near(raw_text: str, label_values: set[str]) -> tuple[str | None, tuple[int, int] | None]:
    for match in _PROX_RE.finditer(raw_text):
        hit = _CAP_PHRASE_RE.match(raw_text, match.end())
        if hit and hit.group(0).casefold() not in label_values | _STOPWORDS:
            return hit.group(0), hit.span()
    return None, None


def predict_rules(raw_text: str, schema: Mapping[str, Any]) -> dict[str, Any]:
    """Predict an E2E record using schema enums, the familyFriendly rule, and phrase rules."""
    text_cf = raw_text.casefold()
    enums = {f: _schema_enum(schema, f) for f in (*_LABEL_FIELDS, "food")}
    label_values = {v.casefold() for f in _LABEL_FIELDS for v in enums[f]}
    food_words = {w for v in enums["food"] for w in v.casefold().split()}
    blocked_name = label_values | {v.casefold() for v in enums["food"]} | food_words

    near, near_span = _find_near(raw_text, label_values)
    masked = raw_text
    if near_span is not None:
        start, end = near_span
        masked = raw_text[:start] + (" " * (end - start)) + raw_text[end:]

    name: str | None = None
    for cue in _NAME_CUE_RE.finditer(masked):
        hit = _CAP_PHRASE_RE.match(masked, cue.end())
        if hit and (cand := _trim_phrase(hit.group(0), blocked_name)):
            name = cand
            break

    if name is None:
        candidates = [
            (len(cand.split()), -match.start(), cand)
            for match in _CAP_PHRASE_RE.finditer(masked)
            if (cand := _trim_phrase(match.group(0), blocked_name))
        ]
        if candidates:
            name = max(candidates)[2]

    prediction: dict[str, Any] = {f: _longest_enum(text_cf, enums[f]) for f in _LABEL_FIELDS}
    prediction["food"] = _longest_enum(masked.casefold(), enums["food"])
    prediction["familyFriendly"] = predict_record(
        raw_text, {}, ("familyFriendly",), family_rule=True
    )["familyFriendly"]
    prediction["near"] = near
    prediction["name"] = name
    return {field: prediction[field] for field in schema["properties"]}
