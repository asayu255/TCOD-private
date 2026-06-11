# -*- coding: utf-8 -*-
"""Schema definition for per-turn diagnostic JSONL records.

One JSONL line per *policy* turn (a turn where the logged policy acted).
Episode-level fields are repeated on every turn record of the episode so
each line is self-contained, except ``replay_prefix`` which is only stored
on the first turn record to bound file size.
"""
import re
from typing import Optional, Union

SCHEMA_VERSION = 1

POLICY_STUDENT = "student"
POLICY_TEACHER = "teacher"
POLICY_STUDENT_INIT = "student_init"

WORKFLOW_OPD = "opd"
WORKFLOW_TCOD_B2F = "tcod_b2f"
WORKFLOW_DIAG_ROLLOUT = "diag_rollout"

# Turn-level fields present on every record (values may be None).
TURN_FIELDS = (
    "diag_schema",
    "run_uid",
    "batch_id",
    "training_step",
    "policy",
    "workflow",
    "is_eval",
    "game_file",
    "task_type",
    "turn_index",
    "abs_env_step",
    "observation",
    "admissible_commands",
    "response_text",
    "user_content",
    "action_raw",
    "action_canonical",
    "next_observation",
    "kl_sum",
    "response_token_count",
    "facts",
    # episode-level (repeated on each turn record)
    "checkpoint_step",
    "final_reward",
    "env_done",
    "env_rounds",
    "won",
    "lost",
    "num_policy_turns",
    "max_env_steps",
    "temperature",
)

KNOWN_TASK_PREFIXES = (
    "pick_and_place_with_movable_recep",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
    "look_at_obj_in_light",
    "pick_and_place_simple",
)

_INT_PREFIX_RE = re.compile(r"^(\d+)")


def parse_training_step(batch_id: Union[int, str, None]) -> Optional[int]:
    """Extract the integer training step from a batch id.

    Explorer batch ids are ints for train batches and strings like
    ``"5/eval_name"`` for eval batches.
    """
    if batch_id is None:
        return None
    if isinstance(batch_id, int):
        return batch_id
    m = _INT_PREFIX_RE.match(str(batch_id))
    return int(m.group(1)) if m else None


def parse_task_type(game_file: Optional[str]) -> str:
    """Parse the ALFWorld task type from a game file path."""
    if not game_file:
        return "unknown"
    for part in str(game_file).split("/"):
        for prefix in KNOWN_TASK_PREFIXES:
            if part.startswith(prefix):
                return prefix
    return "unknown"


def validate_record(record: dict) -> bool:
    """Cheap structural validation used by the offline dataset builder."""
    if not isinstance(record, dict):
        return False
    if record.get("diag_schema") != SCHEMA_VERSION:
        return False
    for key in ("run_uid", "policy", "turn_index", "num_policy_turns"):
        if key not in record:
            return False
    return True
