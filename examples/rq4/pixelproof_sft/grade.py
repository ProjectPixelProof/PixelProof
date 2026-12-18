"""Answer matching shared by the held-out evaluation and the benchmark scripts.

extract_answer maps a model's free-text reply onto one of the offered
candidates. It is the parser used for every number reported in the paper's
fine-tuning section.
"""

import re


def normalize(text: str) -> str:
    return re.sub(r"[\s\.\,\!\:\;\"\'\*\)\(]+$", "", text.strip().lower()).strip()


def extract_answer(raw: str, candidates: list[str]) -> tuple[str | None, str]:
    """Return (matched_candidate, method). method explains how the match was made."""
    first_line = raw.strip().splitlines()[0] if raw.strip() else ""
    norm = normalize(first_line)
    by_norm = {c.lower(): c for c in candidates}

    if norm in by_norm:
        return by_norm[norm], "exact"

    # e.g. "answer: red" / "the answer is red"
    tail = norm.split()[-1] if norm.split() else ""
    if tail in by_norm:
        return by_norm[tail], "last_word"

    # word-boundary scan of the full output; single-letter candidates stay
    # case-sensitive so the article "a" never matches candidate "A".
    found = []
    for cand in candidates:
        flags = 0 if len(cand) == 1 and cand.isalpha() else re.IGNORECASE
        if re.search(rf"\b{re.escape(cand)}\b", raw, flags):
            found.append(cand)
    if len(found) == 1:
        return found[0], "unique_mention"
    if found:
        first = min(found, key=lambda c: raw.lower().index(c.lower()))
        return first, "first_mention"

    # glitchy outputs like 'ةno' / 'tNo': accept a candidate embedded as a
    # substring, but only when exactly one candidate matches.
    sub = [c for c in candidates if len(c) > 1 and c.lower() in raw.lower()]
    if len(sub) == 1:
        return sub[0], "substring"
    return None, "no_match"
