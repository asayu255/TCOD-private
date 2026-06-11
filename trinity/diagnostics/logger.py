# -*- coding: utf-8 -*-
"""Episode-atomic JSONL diagnostic logging for workflow actors.

Each Ray ``WorkflowRunner`` actor is its own process, so per-process files
(``{hostname}-pid{pid}-{uuid8}.jsonl``) never contend. ``diag_log_dir`` must
be an absolute path on a filesystem shared across nodes.

Logging must never kill training: all public methods swallow exceptions
after printing a one-time warning.
"""
import json
import os
import socket
import time
import uuid
from typing import Dict, List, Optional

from trinity.diagnostics.canonicalize import canonicalize_action
from trinity.diagnostics.schema import (
    SCHEMA_VERSION,
    parse_task_type,
    parse_training_step,
)


class DiagJsonlWriter:
    """Append-only JSONL writer, one file per (process, log dir, policy tag)."""

    _instances: Dict[str, "DiagJsonlWriter"] = {}

    def __init__(self, log_dir: str, policy_tag: str):
        out_dir = os.path.join(log_dir, policy_tag)
        os.makedirs(out_dir, exist_ok=True)
        fname = "{}-pid{}-{}.jsonl".format(
            socket.gethostname(), os.getpid(), uuid.uuid4().hex[:8]
        )
        self.path = os.path.join(out_dir, fname)
        self._file = None

    @classmethod
    def get(cls, log_dir: str, policy_tag: str) -> "DiagJsonlWriter":
        key = "{}::{}::{}".format(os.getpid(), log_dir, policy_tag)
        if key not in cls._instances:
            cls._instances[key] = cls(log_dir, policy_tag)
        return cls._instances[key]

    def write_records(self, records: List[dict]) -> None:
        if self._file is None:
            self._file = open(self.path, "a", encoding="utf-8")
        for record in records:
            self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()


class EpisodeDiagAccumulator:
    """Buffers per-turn diagnostic records and writes them atomically at episode end."""

    _warned = False

    def __init__(
        self,
        log_dir: Optional[str],
        *,
        policy_tag: str,
        workflow: str,
        batch_id=None,
        is_eval: bool = False,
        game_file: Optional[str] = None,
        max_env_steps: Optional[int] = None,
        temperature: Optional[float] = None,
        checkpoint_step: int = 0,
        replay_prefix: Optional[List[dict]] = None,
    ):
        self.enabled = log_dir is not None
        if not self.enabled:
            return
        self._log_dir = log_dir
        self._policy_tag = policy_tag
        self._turns: List[dict] = []
        self._broken = False
        self._static = {
            "diag_schema": SCHEMA_VERSION,
            "run_uid": "{}/{}".format(batch_id, uuid.uuid4().hex[:8]),
            "batch_id": batch_id,
            "training_step": parse_training_step(batch_id),
            "policy": policy_tag,
            "workflow": workflow,
            "is_eval": bool(is_eval),
            "game_file": game_file,
            "task_type": parse_task_type(game_file),
            "checkpoint_step": checkpoint_step,
            "max_env_steps": max_env_steps,
            "temperature": temperature,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
        }
        self._replay_prefix = replay_prefix or []

    def _warn_once(self, exc: Exception) -> None:
        self._broken = True
        if not EpisodeDiagAccumulator._warned:
            EpisodeDiagAccumulator._warned = True
            print(f"[diagnostics] logging failed (disabled for this episode): {exc!r}")

    def record_turn(
        self,
        *,
        turn_index: int,
        observation: str,
        admissible_commands: Optional[List[str]],
        response_text: str,
        action_raw: str,
        next_observation: Optional[str] = None,
        facts: Optional[List[str]] = None,
        user_content: Optional[str] = None,
        response_token_count: Optional[int] = None,
    ) -> None:
        if not self.enabled or self._broken:
            return
        try:
            checkpoint_step = self._static["checkpoint_step"]
            record = dict(self._static)
            record.update(
                {
                    "turn_index": turn_index,
                    "abs_env_step": checkpoint_step + turn_index,
                    "observation": observation,
                    "admissible_commands": list(admissible_commands or []),
                    "response_text": response_text,
                    "user_content": user_content,
                    "action_raw": action_raw,
                    "action_canonical": canonicalize_action(action_raw, admissible_commands),
                    "next_observation": next_observation,
                    "facts": facts,
                    "kl_sum": None,
                    "response_token_count": response_token_count,
                }
            )
            self._turns.append(record)
        except Exception as e:  # noqa: BLE001
            self._warn_once(e)

    def set_turn_kl(self, turn_index: int, kl_sum: float, n_tokens: int) -> None:
        if not self.enabled or self._broken:
            return
        try:
            self._turns[turn_index]["kl_sum"] = float(kl_sum)
            self._turns[turn_index]["response_token_count"] = int(n_tokens)
        except Exception as e:  # noqa: BLE001
            self._warn_once(e)

    def set_next_observation(self, turn_index: int, next_observation: str) -> None:
        if not self.enabled or self._broken:
            return
        try:
            self._turns[turn_index]["next_observation"] = next_observation
        except Exception as e:  # noqa: BLE001
            self._warn_once(e)

    def finalize(
        self,
        *,
        final_reward: float,
        env_done: bool,
        env_rounds: int,
        won: Optional[bool] = None,
        lost: Optional[bool] = None,
    ) -> None:
        if not self.enabled or self._broken:
            return
        try:
            episode_fields = {
                "final_reward": float(final_reward),
                "env_done": bool(env_done),
                "env_rounds": int(env_rounds),
                "won": won if won is None else bool(won),
                "lost": lost if lost is None else bool(lost),
                "num_policy_turns": len(self._turns),
                "wall_time": time.time(),
            }
            for i, record in enumerate(self._turns):
                record.update(episode_fields)
                record["replay_prefix"] = self._replay_prefix if i == 0 else None
            DiagJsonlWriter.get(self._log_dir, self._policy_tag).write_records(self._turns)
        except Exception as e:  # noqa: BLE001
            self._warn_once(e)

    def finalize_empty(
        self,
        *,
        final_reward: float,
        env_done: bool,
        env_rounds: int,
        won: Optional[bool] = None,
        lost: Optional[bool] = None,
    ) -> None:
        """Write a single zero-policy-turn record (e.g. B2F prefix solved the task)."""
        if not self.enabled or self._broken:
            return
        try:
            record = dict(self._static)
            record.update(
                {
                    "turn_index": -1,
                    "abs_env_step": self._static["checkpoint_step"],
                    "observation": None,
                    "admissible_commands": [],
                    "response_text": None,
                    "user_content": None,
                    "action_raw": None,
                    "action_canonical": None,
                    "next_observation": None,
                    "facts": None,
                    "kl_sum": None,
                    "response_token_count": None,
                    "final_reward": float(final_reward),
                    "env_done": bool(env_done),
                    "env_rounds": int(env_rounds),
                    "won": won if won is None else bool(won),
                    "lost": lost if lost is None else bool(lost),
                    "num_policy_turns": 0,
                    "wall_time": time.time(),
                    "replay_prefix": self._replay_prefix,
                }
            )
            DiagJsonlWriter.get(self._log_dir, self._policy_tag).write_records([record])
        except Exception as e:  # noqa: BLE001
            self._warn_once(e)
