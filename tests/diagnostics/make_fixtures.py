# -*- coding: utf-8 -*-
"""Generate synthetic diagnostic-log fixtures (no alfworld/GPU needed).

Writes JSONL logs in the real diagnostic format by driving
EpisodeDiagAccumulator directly. Used by unit tests and by
``python -m trinity.diagnostics.build_dataset --selftest``.

Regenerate the committed fixtures with:
    python tests/diagnostics/make_fixtures.py [out_dir]
"""
import os
import random
import sys

from trinity.diagnostics.logger import EpisodeDiagAccumulator

ADMISSIBLE = [
    "go to countertop 1",
    "go to drawer 1",
    "take plate 1 from countertop 1",
    "put plate 1 in/on countertop 1",
    "open drawer 1",
    "clean plate 1 with sinkbasin 1",
    "look",
    "inventory",
    "help",
]

FIRST_OBS = (
    "-= Welcome to TextWorld, ALFRED! =- You are in the middle of a room. "
    "Looking quickly around you, you see a countertop 1, a drawer 1, and a "
    "sinkbasin 1. Your task is to: put a clean plate in countertop."
)

FACTS_POOL = [
    "atLocation(agent1,countertop1)",
    "inReceptacle(plate1,countertop1)",
    "isClean(plate1)",
    "isOpen(drawer1)",
    "atLocation(agent1,drawer1)",
    "holds(agent1,plate1)",
    "inReceptacle(fork1,drawer1)",
]


def _game_files(prefix: str, n: int):
    """Deterministic game-file names spanning train/test under the default split."""
    from trinity.diagnostics.build_dataset import _split_of

    names, candidates = [], 0
    n_test_target = max(1, n // 4)
    n_test = 0
    while len(names) < n:
        candidates += 1
        name = (
            f"/data/alfworld/pick_clean_then_place_in_recep-Plate-None-CounterTop-"
            f"{prefix}{candidates}/trial/game.tw-pddl"
        )
        split = _split_of(name, 0.2, 0)
        if split == "test" and n_test < n_test_target:
            names.append(name)
            n_test += 1
        elif split == "train" and (len(names) - n_test) < (n - n_test_target):
            names.append(name)
    return names


def _write_episode(
    log_dir,
    *,
    policy,
    workflow,
    batch_id,
    game_file,
    n_turns,
    rng,
    checkpoint_step=0,
    replay_prefix=None,
    with_kl=True,
    with_facts=True,
    invalid_at=None,
    is_eval=False,
    final_reward=None,
):
    acc = EpisodeDiagAccumulator(
        log_dir,
        policy_tag=policy,
        workflow=workflow,
        batch_id=batch_id,
        is_eval=is_eval,
        game_file=game_file,
        max_env_steps=30,
        temperature=1.0,
        checkpoint_step=checkpoint_step,
        replay_prefix=replay_prefix,
    )
    for t in range(n_turns):
        valid_actions = [a for a in ADMISSIBLE if a != "help"]
        if invalid_at is not None and t == invalid_at:
            action = "grab the dish quickly"
        else:
            action = rng.choice(valid_actions)
        obs = FIRST_OBS if (t == 0 and not replay_prefix) else f"You arrive at location {t}. Nothing happens."
        think = f"<think>I should {action} because step {t}.</think>"
        acc.record_turn(
            turn_index=t,
            observation=obs,
            admissible_commands=ADMISSIBLE,
            response_text=f"{think}\n<action>{action}</action>",
            action_raw=action,
            next_observation=f"You arrive at location {t + 1}. Nothing happens.",
            facts=rng.sample(FACTS_POOL, 4) if with_facts else None,
            user_content=f"Observation: {obs}\nChoose an action.",
        )
        if with_kl:
            # Drift-like KL: grows with depth for students
            acc.set_turn_kl(t, 0.1 * (t + 1) + rng.random() * 0.05, 50 + t)
    success = rng.random() > 0.5 if final_reward is None else bool(final_reward)
    acc.finalize(
        final_reward=1.0 if success else 0.0,
        env_done=success,
        env_rounds=checkpoint_step + n_turns,
        won=success,
        lost=False,
    )


def generate(out_dir: str) -> None:
    rng = random.Random(7)

    teacher_games = _game_files("T", 8)
    for i, game_file in enumerate(teacher_games):
        _write_episode(
            out_dir,
            policy="teacher",
            workflow="diag_rollout",
            batch_id=1 + i % 4,
            game_file=game_file,
            n_turns=rng.randint(3, 6),
            rng=rng,
            with_kl=False,
        )

    student_games = _game_files("S", 12)
    # OPD episodes across training steps
    for i, game_file in enumerate(student_games[:8]):
        _write_episode(
            out_dir,
            policy="student",
            workflow="opd",
            batch_id=[5, 60, 120, 240][i % 4],
            game_file=game_file,
            n_turns=rng.randint(3, 7),
            rng=rng,
            invalid_at=1 if i == 0 else None,
            with_facts=(i != 1),  # one episode with facts null
        )
    # B2F episode with replay prefix
    replay_prefix = [
        {"observation": FIRST_OBS, "action": "go to countertop 1"},
        {"observation": "You arrive at countertop 1.", "action": "take plate 1 from countertop 1"},
    ]
    _write_episode(
        out_dir,
        policy="student",
        workflow="tcod_b2f",
        batch_id=10,
        game_file=student_games[8],
        n_turns=4,
        rng=rng,
        checkpoint_step=2,
        replay_prefix=replay_prefix,
    )
    # Zero-policy-turn B2F episode (prefix solved the task)
    acc = EpisodeDiagAccumulator(
        out_dir,
        policy_tag="student",
        workflow="tcod_b2f",
        batch_id=15,
        is_eval=False,
        game_file=student_games[9],
        max_env_steps=30,
        temperature=1.0,
        checkpoint_step=5,
        replay_prefix=replay_prefix,
    )
    acc.finalize_empty(final_reward=1.0, env_done=True, env_rounds=5, won=True, lost=False)
    # Eval episode (string batch_id)
    _write_episode(
        out_dir,
        policy="student",
        workflow="opd",
        batch_id="5/alfworld_eval_seen",
        game_file=student_games[10],
        n_turns=3,
        rng=rng,
        is_eval=True,
    )
    # Plain extra episode
    _write_episode(
        out_dir,
        policy="student",
        workflow="opd",
        batch_id=200,
        game_file=student_games[11],
        n_turns=5,
        rng=rng,
    )
    print(f"[make_fixtures] wrote fixtures under {out_dir}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data"
    )
    generate(target)
