# -*- coding: utf-8 -*-
"""Abstraction-ladder (L1..L5) text rendering from diagnostic logs.

An *episode* is the list of its per-turn JSONL records sorted by
``turn_index``, with ``replay_prefix`` taken from the first record (B2F).
For policy turn ``t`` the absolute env step is ``s = checkpoint_step + t``.

Levels:
    L1  raw history h: per-turn rendered prompts + responses (CoT included)
    L2  c(h): TASK + OBS/ACT sequence, CoT and instruction boilerplate
        stripped, raw action phrasing retained
    L3  c(h) with every action replaced by its canonical form
    L4  L3 + abstracted next observation (transition)
    L5  gold symbolic state (textworld facts); falls back to the observation
        proxy when facts were not logged (flagged ``l5_proxy``)

All functions are pure and stdlib-only.
"""
from typing import Dict, List, Optional, Tuple

from trinity.diagnostics.canonicalize import (
    canonical_action_token,
    canonicalize_action,
    parse_verb_args,
)

LEVELS = ("L1", "L2", "L3", "L4", "L5")

_TASK_MARKER = "Your task is to: "


def extract_task(observation: Optional[str]) -> str:
    """Extract the task description from a (reset) observation, '' if absent."""
    if not observation:
        return ""
    idx = observation.find(_TASK_MARKER)
    if idx < 0:
        return ""
    task = observation[idx + len(_TASK_MARKER):].strip()
    # Task line usually ends at the first newline
    return task.split("\n")[0].strip().rstrip(".")


def sort_episode(records: List[dict]) -> List[dict]:
    """Sort an episode's records by turn index, dropping zero-turn markers."""
    return sorted(
        (r for r in records if r.get("turn_index", -1) >= 0),
        key=lambda r: r["turn_index"],
    )


def build_episode_context(records: List[dict]) -> Dict[str, object]:
    """Precompute the full env-step sequence (replay prefix + policy turns).

    Returns dict with:
        task: task description string
        steps: list of {obs, action_raw, action_token, is_replay} per env step
        turns: sorted policy-turn records
    """
    turns = sort_episode(records)
    replay_prefix = []
    for r in records:
        if r.get("replay_prefix"):
            replay_prefix = r["replay_prefix"]
            break

    steps: List[dict] = []
    for entry in replay_prefix:
        action = entry.get("action", "")
        parsed = parse_verb_args(action)
        token = canonical_action_token(
            {"invalid": False, "verb": parsed["verb"], "args": parsed["args"]}
        )
        steps.append(
            {
                "obs": entry.get("observation", ""),
                "action_raw": action,
                "action_token": token,
                "is_replay": True,
            }
        )
    for r in turns:
        canonical = r.get("action_canonical")
        if not canonical:
            canonical = canonicalize_action(
                r.get("action_raw", ""), r.get("admissible_commands")
            )
        steps.append(
            {
                "obs": r.get("observation", ""),
                "action_raw": r.get("action_raw", ""),
                "action_token": canonical_action_token(canonical),
                "is_replay": False,
            }
        )

    first_obs = steps[0]["obs"] if steps else ""
    return {"task": extract_task(first_obs), "steps": steps, "turns": turns}


def render_l1(ctx: Dict[str, object], turn_idx: int) -> str:
    """Raw realized history: rendered prompts + responses up to turn_idx."""
    parts = []
    for r in ctx["turns"][: turn_idx + 1]:
        user = r.get("user_content") or r.get("observation") or ""
        assistant = r.get("response_text") or ""
        parts.append(f"<|user|>\n{user}\n<|assistant|>\n{assistant}")
    return "\n".join(parts)


def _render_obs_act(
    ctx: Dict[str, object],
    turn_idx: int,
    history_window: int,
    use_canonical: bool,
) -> str:
    turn = ctx["turns"][turn_idx]
    checkpoint_step = turn.get("checkpoint_step", 0) or 0
    s = checkpoint_step + turn["turn_index"]
    steps = ctx["steps"][: s + 1]

    start = max(0, len(steps) - history_window)
    lines = [f"TASK: {ctx['task']}"]
    for i in range(start, len(steps)):
        step = steps[i]
        act = step["action_token"] if use_canonical else step["action_raw"]
        lines.append(f"OBS[{i}]: {step['obs']}")
        lines.append(f"ACT[{i}]: {act}")
    return "\n".join(lines)


def render_l2(ctx: Dict[str, object], turn_idx: int, history_window: int = 8) -> str:
    return _render_obs_act(ctx, turn_idx, history_window, use_canonical=False)


def render_l3(ctx: Dict[str, object], turn_idx: int, history_window: int = 8) -> str:
    return _render_obs_act(ctx, turn_idx, history_window, use_canonical=True)


def render_l4(ctx: Dict[str, object], turn_idx: int, history_window: int = 8) -> str:
    turn = ctx["turns"][turn_idx]
    base = render_l3(ctx, turn_idx, history_window)
    next_obs = turn.get("next_observation") or ""
    is_last = turn_idx == len(ctx["turns"]) - 1
    if is_last and turn.get("env_done"):
        won = turn.get("won")
        return f"{base}\nNEXT_OBS: <TERMINAL won={won}> {next_obs}"
    return f"{base}\nNEXT_OBS: {next_obs}"


def render_l5(ctx: Dict[str, object], turn_idx: int) -> Tuple[str, bool]:
    """Returns (text, l5_proxy_flag)."""
    turn = ctx["turns"][turn_idx]
    facts = turn.get("facts")
    if facts:
        return "FACTS: " + "; ".join(sorted(facts)), False
    return "DESC: " + (turn.get("observation") or ""), True


def render_level(
    ctx: Dict[str, object],
    turn_idx: int,
    level: str,
    history_window: int = 8,
) -> Tuple[str, bool]:
    """Render one level for one policy turn. Returns (text, l5_proxy_flag)."""
    if level == "L1":
        return render_l1(ctx, turn_idx), False
    if level == "L2":
        return render_l2(ctx, turn_idx, history_window), False
    if level == "L3":
        return render_l3(ctx, turn_idx, history_window), False
    if level == "L4":
        return render_l4(ctx, turn_idx, history_window), False
    if level == "L5":
        return render_l5(ctx, turn_idx)
    raise ValueError(f"Unknown level: {level}")
