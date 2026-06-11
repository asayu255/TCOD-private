# -*- coding: utf-8 -*-
"""Build per-level discriminator datasets from diagnostic JSONL logs.

Reads teacher / student / student-init diagnostic logs, renders the L1..L5
abstraction-ladder texts for every policy turn, and writes a single
``turns.parquet`` (one row per turn per level) plus ``meta.json``.

Usage:
    python -m trinity.diagnostics.build_dataset \
        --teacher-logs DIR [DIR ...] --student-logs DIR [DIR ...] \
        [--student-init-logs DIR ...] --out DIR [options]

    python -m trinity.diagnostics.build_dataset --selftest
"""
import argparse
import glob
import hashlib
import json
import os
from collections import defaultdict
from typing import Dict, List, Optional

from trinity.diagnostics import levels as levels_mod
from trinity.diagnostics.schema import validate_record

DEFAULT_STEP_BUCKETS = (0, 50, 100, 150, 200, 250)
DEFAULT_DEPTH_BUCKETS = (0, 3, 7, 15)
REF_BUCKET = "ref"  # step bucket assigned to teacher / student_init rows


def _split_of(game_file: str, test_frac: float, seed: int) -> str:
    h = hashlib.sha1(f"{seed}:{game_file}".encode("utf-8")).hexdigest()
    return "test" if int(h, 16) % 100 < int(test_frac * 100) else "train"


def _bucket_label(value: Optional[int], boundaries) -> str:
    if value is None:
        return "unknown"
    bounds = list(boundaries)
    for lo, hi in zip(bounds, bounds[1:]):
        if lo <= value < hi:
            return f"[{lo},{hi})"
    if value >= bounds[-1]:
        return f"[{bounds[-1]},inf)"
    return f"(-inf,{bounds[0]})"


def read_episodes(log_dirs: List[str]) -> Dict[str, List[dict]]:
    """Read all *.jsonl under the given dirs, grouped by run_uid."""
    import jsonlines

    episodes: Dict[str, List[dict]] = defaultdict(list)
    n_bad = 0
    for log_dir in log_dirs:
        paths = sorted(glob.glob(os.path.join(log_dir, "**", "*.jsonl"), recursive=True))
        if not paths:
            print(f"[build_dataset] WARNING: no .jsonl files under {log_dir}")
        for path in paths:
            with jsonlines.open(path, mode="r") as reader:
                for record in reader.iter(skip_invalid=True):
                    if not validate_record(record):
                        n_bad += 1
                        continue
                    episodes[record["run_uid"]].append(record)
    if n_bad:
        print(f"[build_dataset] dropped {n_bad} malformed records")
    return episodes


def episode_rows(
    records: List[dict],
    levels: List[str],
    history_window: int,
    test_frac: float,
    seed: int,
    step_buckets,
    depth_buckets,
) -> List[dict]:
    """Render all requested levels for all policy turns of one episode."""
    ctx = levels_mod.build_episode_context(records)
    turns = ctx["turns"]
    if not turns:
        return []

    first = turns[0]
    policy = first.get("policy", "student")
    is_ref = policy in ("teacher", "student_init")
    game_file = first.get("game_file") or ""
    split = _split_of(game_file, test_frac, seed)

    rows = []
    for turn_idx, turn in enumerate(turns):
        canonical = turn.get("action_canonical") or {}
        kl_sum = turn.get("kl_sum")
        n_tokens = turn.get("response_token_count")
        kl_per_token = (
            kl_sum / n_tokens if kl_sum is not None and n_tokens else None
        )
        base = {
            "run_uid": turn["run_uid"],
            "game_file": game_file,
            "task_type": turn.get("task_type", "unknown"),
            "split": split,
            "policy": policy,
            "label": 1 if policy == "teacher" else 0,
            "training_step": turn.get("training_step"),
            "step_bucket": REF_BUCKET
            if is_ref
            else _bucket_label(turn.get("training_step"), step_buckets),
            "turn_index": turn["turn_index"],
            "abs_env_step": turn.get("abs_env_step", turn["turn_index"]),
            "depth_bucket": _bucket_label(
                turn.get("abs_env_step", turn["turn_index"]), depth_buckets
            ),
            "checkpoint_step": turn.get("checkpoint_step", 0),
            "workflow": turn.get("workflow", "unknown"),
            "is_eval": bool(turn.get("is_eval", False)),
            "kl_sum": kl_sum,
            "kl_per_token": kl_per_token,
            "response_token_count": n_tokens,
            "invalid_action": bool(canonical.get("invalid", False)),
            "action_verb": canonical.get("verb", ""),
            "final_reward": turn.get("final_reward"),
            "env_done": bool(turn.get("env_done", False)),
            "env_rounds": turn.get("env_rounds"),
            "won": turn.get("won"),
            "lost": turn.get("lost"),
            "num_policy_turns": turn.get("num_policy_turns"),
        }
        for level in levels:
            text, l5_proxy = levels_mod.render_level(
                ctx, turn_idx, level, history_window
            )
            row = dict(base)
            row.update(
                {
                    "example_id": f"{turn['run_uid']}/{turn['turn_index']}/{level}",
                    "level": level,
                    "text": text,
                    "facts": turn.get("facts") if level == "L5" else None,
                    "l5_proxy": l5_proxy,
                    "text_len_chars": len(text),
                }
            )
            rows.append(row)
    return rows


def build(args) -> str:
    import pandas as pd

    levels = list(args.levels)
    step_buckets = [int(x) for x in str(args.step_buckets).split(",")]
    sources = [("teacher", args.teacher_logs), ("student", args.student_logs)]
    if args.student_init_logs:
        sources.append(("student_init", args.student_init_logs))

    all_rows: List[dict] = []
    counts: Dict[str, int] = defaultdict(int)
    for expected_policy, dirs in sources:
        if not dirs:
            continue
        episodes = read_episodes(dirs)
        for run_uid, records in episodes.items():
            policy = records[0].get("policy", "student")
            if records[0].get("is_eval") and not args.include_eval:
                counts[f"skipped_eval_{policy}"] += 1
                continue
            if (
                policy == "teacher"
                and args.teacher_filter == "success"
                and not records[0].get("final_reward")
            ):
                counts["skipped_teacher_failure"] += 1
                continue
            rows = episode_rows(
                records,
                levels,
                args.history_window,
                args.test_frac,
                args.seed,
                step_buckets,
                DEFAULT_DEPTH_BUCKETS,
            )
            all_rows.extend(rows)
            counts[f"episodes_{policy}"] += 1

    if not all_rows:
        raise SystemExit("[build_dataset] no rows produced; check log dirs")

    df = pd.DataFrame(all_rows)

    if args.max_per_class:
        kept = []
        for (level, label), group in df.groupby(["level", "label"]):
            run_uids = group["run_uid"].drop_duplicates().sample(
                frac=1.0, random_state=args.seed
            )
            keep_uids = set()
            n = 0
            for uid in run_uids:
                n += int((group["run_uid"] == uid).sum())
                keep_uids.add(uid)
                if n >= args.max_per_class:
                    break
            kept.append(group[group["run_uid"].isin(keep_uids)])
        df = pd.concat(kept, ignore_index=True)

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "turns.parquet")
    df.to_parquet(out_path, index=False)

    cell_counts = (
        df.groupby(["level", "policy", "split", "step_bucket", "depth_bucket"])
        .size()
        .reset_index(name="n")
        .to_dict(orient="records")
    )
    meta = {
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "episode_counts": dict(counts),
        "n_rows": int(len(df)),
        "l5_proxy_frac": float(df[df["level"] == "L5"]["l5_proxy"].mean())
        if (df["level"] == "L5").any()
        else None,
        "cell_counts": cell_counts,
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    print(f"[build_dataset] wrote {len(df)} rows -> {out_path}")
    return out_path


def selftest() -> None:
    """Run the full offline chain on bundled test fixtures (no GPU needed)."""
    import tempfile

    fixture_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "tests",
        "diagnostics",
        "data",
    )
    if not os.path.isdir(fixture_dir):
        raise SystemExit(f"[selftest] fixture dir not found: {fixture_dir}")

    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "dataset")
        args = make_parser().parse_args(
            [
                "--teacher-logs",
                os.path.join(fixture_dir, "teacher"),
                "--student-logs",
                os.path.join(fixture_dir, "student"),
                "--out",
                out,
                "--history-window",
                "4",
            ]
        )
        dataset_path = build(args)

        from trinity.diagnostics import embed as embed_mod
        from trinity.diagnostics import probe as probe_mod

        emb_dir = os.path.join(out, "emb")
        embed_mod.run(
            dataset=dataset_path, model="fake", out=emb_dir, device="cpu", batch_size=8
        )
        probe_mod.run(
            dataset=dataset_path,
            embeddings=emb_dir,
            out=out,
            levels=("L1", "L2", "L3", "L4", "L5"),
            probe="linear",
            bootstrap=20,
        )

        from trinity.diagnostics.analysis import (
            exp1_separability,
            exp2_leadtime,
            exp3_depth_drift,
            report,
        )

        exp1_separability.run(root=out)
        exp2_leadtime.run(root=out)
        exp3_depth_drift.run(root=out)
        report.run(root=out)

        report_path = os.path.join(out, "analysis", "report.md")
        assert os.path.exists(report_path), "report.md was not produced"
        print("[selftest] OK — full offline chain ran on fixtures")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-logs", nargs="+", default=[])
    parser.add_argument("--student-logs", nargs="+", default=[])
    parser.add_argument("--student-init-logs", nargs="+", default=[])
    parser.add_argument("--out", default=None)
    parser.add_argument(
        "--levels", nargs="+", default=["L1", "L2", "L3", "L4", "L5"]
    )
    parser.add_argument("--history-window", type=int, default=8)
    parser.add_argument("--test-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--step-buckets", default="0,50,100,150,200,250")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument(
        "--teacher-filter", choices=["all", "success"], default="all"
    )
    parser.add_argument("--include-eval", action="store_true")
    parser.add_argument("--selftest", action="store_true")
    return parser


def main() -> None:
    args = make_parser().parse_args()
    if args.selftest:
        selftest()
        return
    if not args.out or not (args.teacher_logs and args.student_logs):
        raise SystemExit(
            "--teacher-logs, --student-logs and --out are required (or use --selftest)"
        )
    build(args)


if __name__ == "__main__":
    main()
