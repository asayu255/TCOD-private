# -*- coding: utf-8 -*-
"""Shared helpers for the analysis scripts."""
import json
import os
from typing import Optional


def out_dir(root: str, name: str) -> str:
    path = os.path.join(root, "analysis", name)
    os.makedirs(path, exist_ok=True)
    return path


def write_results(root: str, name: str, results: dict) -> str:
    path = os.path.join(out_dir(root, name), "results.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"[{name}] wrote {path}")
    return path


def get_pyplot():
    """Import matplotlib lazily; return None (with a warning) if unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError:
        print("[analysis] matplotlib not installed; skipping figures")
        return None


def save_fig(plt, fig, directory: str, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(directory, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def load_scores(root: str, level: str):
    """Load per-example probe scores for one level, indexed by example_id."""
    import pandas as pd

    path = os.path.join(root, "probes", "scores.parquet")
    scores = pd.read_parquet(path)
    scores = scores[scores["level"] == level]
    return scores.set_index("example_id")["score"]


def merge_turn_scores(root: str, level: str = "L3", split: Optional[str] = None):
    """Join turns.parquet rows of `level` with their probe scores."""
    import pandas as pd

    turns = pd.read_parquet(os.path.join(root, "turns.parquet"))
    turns = turns[(turns["level"] == level) & (~turns["is_eval"])]
    if split:
        turns = turns[turns["split"] == split]
    scores = load_scores(root, level)
    turns = turns.copy()
    turns["score"] = turns["example_id"].map(scores)
    return turns[turns["score"].notna()]
