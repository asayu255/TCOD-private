# -*- coding: utf-8 -*-
"""Action canonicalization for ALFWorld.

The discriminator probes must not be able to read the student's surface
phrasing from the action field, so the canonical form is always one of:

* the *environment-provided* admissible command string (verbatim), when the
  parsed action matches an admissible command after normalization; or
* the literal ``"INVALID_ACTION"`` marker.

Matching is deliberately strict (normalized exact match, then normalized
token-multiset equality); no edit-distance guessing, so the validity
guarantee holds.
"""
import re
from collections import Counter
from typing import Dict, List, Optional

INVALID_ACTION = "INVALID_ACTION"

_WS_RE = re.compile(r"\s+")

# ALFWorld textworld command grammar, most specific first.
_GRAMMAR = (
    (re.compile(r"^go to (?P<a0>.+)$"), "go_to"),
    (re.compile(r"^take (?P<a0>.+) from (?P<a1>.+)$"), "take"),
    (re.compile(r"^move (?P<a0>.+) to (?P<a1>.+)$"), "move"),
    (re.compile(r"^put (?P<a0>.+) (?:in|on|in/on) (?P<a1>.+)$"), "put"),
    (re.compile(r"^heat (?P<a0>.+) with (?P<a1>.+)$"), "heat"),
    (re.compile(r"^cool (?P<a0>.+) with (?P<a1>.+)$"), "cool"),
    (re.compile(r"^clean (?P<a0>.+) with (?P<a1>.+)$"), "clean"),
    (re.compile(r"^slice (?P<a0>.+) with (?P<a1>.+)$"), "slice"),
    (re.compile(r"^open (?P<a0>.+)$"), "open"),
    (re.compile(r"^close (?P<a0>.+)$"), "close"),
    (re.compile(r"^examine (?P<a0>.+)$"), "examine"),
    (re.compile(r"^use (?P<a0>.+)$"), "use"),
    (re.compile(r"^toggle (?P<a0>.+)$"), "toggle"),
    (re.compile(r"^look$"), "look"),
    (re.compile(r"^inventory$"), "inventory"),
)


def normalize(s: str) -> str:
    """Lowercase, collapse whitespace, strip surrounding quotes/punctuation."""
    if s is None:
        return ""
    s = str(s).strip().lower()
    s = s.strip("\"'`")
    s = s.rstrip(".!")
    s = _WS_RE.sub(" ", s).strip()
    return s


def parse_verb_args(command: str) -> Dict[str, object]:
    """Parse a (normalized) ALFWorld command into verb and arguments."""
    norm = normalize(command)
    for pattern, verb in _GRAMMAR:
        m = pattern.match(norm)
        if m:
            args = [m.group(g) for g in sorted(m.groupdict()) if m.group(g)]
            return {"verb": verb, "args": args}
    tokens = norm.split(" ")
    if not tokens or tokens == [""]:
        return {"verb": "", "args": []}
    return {"verb": tokens[0], "args": [" ".join(tokens[1:])] if len(tokens) > 1 else []}


def canonicalize_action(action: str, admissible: Optional[List[str]]) -> Dict[str, object]:
    """Map a raw parsed action onto the admissible command set.

    Returns a dict with:
        admissible_index: index into ``admissible`` (-1 if no match)
        canonical: matched admissible string verbatim, or ``INVALID_ACTION``
        invalid: bool
        verb / args: grammar parse of the canonical (or raw) action
    """
    admissible = admissible or []
    norm_action = normalize(action)

    match_index = -1
    if norm_action:
        normalized_admissible = [normalize(a) for a in admissible]
        for i, na in enumerate(normalized_admissible):
            if admissible[i] == "help":
                continue
            if na == norm_action:
                match_index = i
                break
        if match_index < 0:
            action_tokens = Counter(norm_action.split(" "))
            for i, na in enumerate(normalized_admissible):
                if admissible[i] == "help":
                    continue
                if Counter(na.split(" ")) == action_tokens:
                    match_index = i
                    break

    if match_index >= 0:
        canonical = admissible[match_index]
        parsed = parse_verb_args(canonical)
        return {
            "admissible_index": match_index,
            "canonical": canonical,
            "invalid": False,
            "verb": parsed["verb"],
            "args": parsed["args"],
        }

    parsed = parse_verb_args(action or "")
    return {
        "admissible_index": -1,
        "canonical": INVALID_ACTION,
        "invalid": True,
        "verb": parsed["verb"],
        "args": parsed["args"],
    }


def canonical_action_token(action_canonical: Dict[str, object]) -> str:
    """Render a canonical action as a compact token for L3/L4 texts."""
    if action_canonical.get("invalid", True):
        return "<INVALID>"
    verb = action_canonical.get("verb", "")
    args = action_canonical.get("args", []) or []
    if args:
        return "<{}|{}>".format(verb, "|".join(str(a) for a in args))
    return "<{}>".format(verb)
