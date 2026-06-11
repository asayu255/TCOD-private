# -*- coding: utf-8 -*-
import unittest

from trinity.diagnostics import levels as levels_mod
from trinity.diagnostics.canonicalize import canonicalize_action

ADMISSIBLE = ["go to desk 1", "take pen 1 from desk 1", "look", "help"]

TASK_OBS = (
    "-= Welcome =- You are in a room. Your task is to: put a pen in desk.\n"
    "You see a desk 1."
)


def _turn(turn_index, action, *, checkpoint_step=0, replay_prefix=None, **extra):
    obs = TASK_OBS if (turn_index == 0 and not checkpoint_step) else f"obs {turn_index}"
    record = {
        "diag_schema": 1,
        "run_uid": "1/abc",
        "policy": "student",
        "turn_index": turn_index,
        "abs_env_step": checkpoint_step + turn_index,
        "checkpoint_step": checkpoint_step,
        "observation": obs,
        "admissible_commands": ADMISSIBLE,
        "response_text": f"<think>reason {turn_index}</think>\n<action>{action}</action>",
        "user_content": f"PROMPT[{turn_index}]",
        "action_raw": action,
        "action_canonical": canonicalize_action(action, ADMISSIBLE),
        "next_observation": f"obs {turn_index + 1}",
        "facts": [f"b(z{turn_index})", f"a(x{turn_index},y)"],
        "num_policy_turns": 2,
        "env_done": False,
        "replay_prefix": replay_prefix if turn_index == 0 else None,
    }
    record.update(extra)
    return record


class TestLevels(unittest.TestCase):
    def setUp(self):
        self.records = [
            _turn(0, "go to desk 1"),
            _turn(1, "take pen 1 from desk 1", env_done=True, won=True),
        ]
        self.records[1]["replay_prefix"] = None
        self.ctx = levels_mod.build_episode_context(self.records)

    def test_extract_task(self):
        self.assertEqual(self.ctx["task"], "put a pen in desk")

    def test_l1_includes_cot_and_prompt(self):
        text = levels_mod.render_l1(self.ctx, 1)
        self.assertIn("PROMPT[0]", text)
        self.assertIn("PROMPT[1]", text)
        self.assertIn("<think>reason 1</think>", text)

    def test_l2_strips_cot_keeps_raw_action(self):
        text = levels_mod.render_l2(self.ctx, 1)
        self.assertNotIn("<think>", text)
        self.assertNotIn("PROMPT", text)
        self.assertIn("TASK: put a pen in desk", text)
        self.assertIn("OBS[0]:", text)
        self.assertIn("ACT[1]: take pen 1 from desk 1", text)

    def test_l3_canonical_actions(self):
        text = levels_mod.render_l3(self.ctx, 1)
        self.assertIn("ACT[0]: <go_to|desk 1>", text)
        self.assertIn("ACT[1]: <take|pen 1|desk 1>", text)
        self.assertNotIn("ACT[1]: take pen 1", text)

    def test_l4_transition(self):
        text = levels_mod.render_l4(self.ctx, 0)
        self.assertTrue(text.endswith("NEXT_OBS: obs 1"))
        terminal = levels_mod.render_l4(self.ctx, 1)
        self.assertIn("<TERMINAL won=True>", terminal)

    def test_l5_facts_sorted(self):
        text, proxy = levels_mod.render_l5(self.ctx, 0)
        self.assertFalse(proxy)
        self.assertEqual(text, "FACTS: a(x0,y); b(z0)")

    def test_l5_proxy_fallback(self):
        records = [_turn(0, "look", facts=None)]
        ctx = levels_mod.build_episode_context(records)
        text, proxy = levels_mod.render_l5(ctx, 0)
        self.assertTrue(proxy)
        self.assertTrue(text.startswith("DESC: "))

    def test_invalid_action_token(self):
        records = [_turn(0, "smash everything")]
        ctx = levels_mod.build_episode_context(records)
        text = levels_mod.render_l3(ctx, 0)
        self.assertIn("ACT[0]: <INVALID>", text)

    def test_replay_prefix_merged(self):
        replay = [
            {"observation": TASK_OBS, "action": "go to desk 1"},
            {"observation": "obs r1", "action": "take pen 1 from desk 1"},
        ]
        records = [
            _turn(0, "look", checkpoint_step=2, replay_prefix=replay),
        ]
        ctx = levels_mod.build_episode_context(records)
        self.assertEqual(len(ctx["steps"]), 3)
        self.assertEqual(ctx["task"], "put a pen in desk")
        text = levels_mod.render_l3(ctx, 0)
        # replay steps occupy env steps 0..1; policy turn is env step 2
        self.assertIn("ACT[0]: <go_to|desk 1>", text)
        self.assertIn("ACT[2]: <look>", text)

    def test_history_window_truncation(self):
        records = [_turn(i, "look") for i in range(6)]
        for r in records[1:]:
            r["replay_prefix"] = None
        ctx = levels_mod.build_episode_context(records)
        text = levels_mod.render_l2(ctx, 5, history_window=2)
        self.assertNotIn("OBS[3]:", text)
        self.assertIn("OBS[4]:", text)
        self.assertIn("OBS[5]:", text)
        self.assertIn("TASK:", text)


if __name__ == "__main__":
    unittest.main()
