# -*- coding: utf-8 -*-
import json
import os
import tempfile
import unittest

from trinity.diagnostics.logger import EpisodeDiagAccumulator
from trinity.diagnostics.schema import SCHEMA_VERSION, validate_record


def _read_all(log_dir, tag):
    records = []
    tag_dir = os.path.join(log_dir, tag)
    for name in os.listdir(tag_dir):
        with open(os.path.join(tag_dir, name), encoding="utf-8") as f:
            records += [json.loads(line) for line in f]
    return records


class TestAccumulator(unittest.TestCase):
    def _make(self, log_dir, **kwargs):
        defaults = dict(
            policy_tag="student",
            workflow="opd",
            batch_id=7,
            is_eval=False,
            game_file="/data/pick_and_place_simple-X/trial/game.tw-pddl",
            max_env_steps=30,
            temperature=1.0,
        )
        defaults.update(kwargs)
        return EpisodeDiagAccumulator(log_dir, **defaults)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            acc = self._make(tmp)
            for t in range(3):
                acc.record_turn(
                    turn_index=t,
                    observation=f"obs {t}",
                    admissible_commands=["look", "go to desk 1"],
                    response_text=f"<think>t{t}</think><action>look</action>",
                    action_raw="look",
                    next_observation=f"obs {t + 1}",
                    facts=[f"fact{t}(a,b)"],
                    user_content=f"prompt {t}",
                )
                acc.set_turn_kl(t, 0.5 * t, 40 + t)
            acc.finalize(
                final_reward=1.0, env_done=True, env_rounds=3, won=True, lost=False
            )

            records = _read_all(tmp, "student")
            self.assertEqual(len(records), 3)
            for record in records:
                self.assertTrue(validate_record(record))
                self.assertEqual(record["diag_schema"], SCHEMA_VERSION)
                self.assertEqual(record["num_policy_turns"], 3)
                self.assertEqual(record["training_step"], 7)
                self.assertEqual(record["final_reward"], 1.0)
                self.assertEqual(
                    record["task_type"], "pick_and_place_simple"
                )
            by_turn = sorted(records, key=lambda r: r["turn_index"])
            self.assertEqual(by_turn[1]["kl_sum"], 0.5)
            self.assertEqual(by_turn[1]["response_token_count"], 41)
            # replay_prefix only on the first turn record
            self.assertEqual(by_turn[0]["replay_prefix"], [])
            self.assertIsNone(by_turn[1]["replay_prefix"])
            # action canonicalization happened online
            self.assertFalse(by_turn[0]["action_canonical"]["invalid"])

    def test_eval_batch_id_string(self):
        with tempfile.TemporaryDirectory() as tmp:
            acc = self._make(tmp, batch_id="5/alfworld_eval", is_eval=True)
            acc.record_turn(
                turn_index=0,
                observation="obs",
                admissible_commands=["look"],
                response_text="<action>look</action>",
                action_raw="look",
            )
            acc.finalize(final_reward=0.0, env_done=False, env_rounds=1)
            record = _read_all(tmp, "student")[0]
            self.assertEqual(record["training_step"], 5)
            self.assertTrue(record["is_eval"])

    def test_finalize_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay = [{"observation": "o", "action": "go to desk 1"}]
            acc = self._make(tmp, checkpoint_step=5, replay_prefix=replay)
            acc.finalize_empty(
                final_reward=1.0, env_done=True, env_rounds=5, won=True, lost=False
            )
            record = _read_all(tmp, "student")[0]
            self.assertEqual(record["num_policy_turns"], 0)
            self.assertEqual(record["turn_index"], -1)
            self.assertEqual(record["checkpoint_step"], 5)
            self.assertEqual(record["replay_prefix"], replay)

    def test_disabled_when_no_log_dir(self):
        acc = self._make(None)
        self.assertFalse(acc.enabled)
        # All calls must be no-ops without errors
        acc.record_turn(
            turn_index=0,
            observation="o",
            admissible_commands=[],
            response_text="r",
            action_raw="look",
        )
        acc.set_turn_kl(0, 0.0, 1)
        acc.finalize(final_reward=0.0, env_done=False, env_rounds=0)

    def test_logging_failure_never_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            acc = self._make(tmp)
            # Out-of-range set_turn_kl must not raise
            acc.set_turn_kl(99, 1.0, 10)


if __name__ == "__main__":
    unittest.main()
