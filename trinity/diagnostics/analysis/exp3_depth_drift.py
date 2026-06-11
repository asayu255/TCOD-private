# -*- coding: utf-8 -*-
"""Exp3: depth vs drift — which actually predicts failure?

(i)  Depth-stratified: within each turn-depth bucket, does the drift score
     predict trajectory failure (and conversely, does depth predict failure
     within drift quartiles)? Naive whole-population comparisons cannot
     settle this because depth and drift are correlated by construction.
(ii) TCOD-B2F natural experiment: B2F places the student at deep turns via
     expert-replayed prefixes, creating "deep but low-drift" cells. If
     failure follows drift rather than depth there, depth is a coarse proxy.

Usage: python -m trinity.diagnostics.analysis.exp3_depth_drift --root DIR
"""
import argparse

import numpy as np

from trinity.diagnostics.analysis.common import (
    get_pyplot,
    merge_turn_scores,
    out_dir,
    save_fig,
    write_results,
)
from trinity.diagnostics.metrics import auc, spearman

EARLY_TURNS = 3  # turns after takeover used for the B2F early-drift measure


def _quartile_labels(values: np.ndarray) -> np.ndarray:
    qs = np.nanpercentile(values, [25, 50, 75])
    return np.digitize(values, qs)  # 0..3


def run(root: str, score_level: str = "L3") -> dict:
    import pandas as pd

    merged = merge_turn_scores(root, level=score_level)
    students = merged[merged["policy"] == "student"].copy()
    directory = out_dir(root, "exp3")
    if students.empty:
        results = {"error": "no student rows"}
        write_results(root, "exp3", results)
        return results

    students["failed"] = (students["final_reward"].fillna(0) == 0).astype(int)

    # ---- (i) depth-stratified analysis on per-(trajectory, depth-bucket) units
    units = (
        students.groupby(["run_uid", "depth_bucket"])
        .agg(drift=("score", "mean"), failed=("failed", "first"))
        .reset_index()
    )
    drift_auc_by_depth = {}
    for db, group in units.groupby("depth_bucket"):
        if group["failed"].nunique() == 2 and len(group) >= 10:
            drift_auc_by_depth[str(db)] = {
                "auc_drift_predicts_failure": auc(
                    group["drift"].to_numpy(), group["failed"].to_numpy()
                ),
                "n": len(group),
            }

    # Converse: within drift quartiles, does depth predict failure?
    traj = (
        students.groupby("run_uid")
        .agg(
            drift=("score", "mean"),
            failed=("failed", "first"),
            max_depth=("abs_env_step", "max"),
        )
        .reset_index()
    )
    traj["drift_q"] = _quartile_labels(traj["drift"].to_numpy())
    depth_auc_by_drift_q = {}
    for q, group in traj.groupby("drift_q"):
        if group["failed"].nunique() == 2 and len(group) >= 10:
            depth_auc_by_drift_q[f"q{int(q)}"] = {
                "auc_depth_predicts_failure": auc(
                    group["max_depth"].to_numpy(), group["failed"].to_numpy()
                ),
                "n": len(group),
            }

    # Failure-rate heatmap over (depth bucket x drift quartile) of unit cells
    units["drift_q"] = _quartile_labels(units["drift"].to_numpy())
    heatmap = (
        units.groupby(["depth_bucket", "drift_q"])["failed"]
        .agg(["mean", "size"])
        .reset_index()
        .rename(columns={"mean": "failure_rate", "size": "n"})
    )

    # ---- (ii) B2F natural experiment
    b2f = students[(students["workflow"] == "tcod_b2f") & (students["checkpoint_step"] > 0)]
    opd = students[students["workflow"] == "opd"]
    b2f_results = {}
    if not b2f.empty:
        b2f_early = b2f[b2f["turn_index"] < EARLY_TURNS]
        takeover = (
            b2f_early.groupby("run_uid")
            .agg(
                early_drift=("score", "mean"),
                checkpoint_step=("checkpoint_step", "first"),
                failed=("failed", "first"),
                depth_bucket=("depth_bucket", "first"),
            )
            .reset_index()
        )
        # Manipulation check: are deep B2F prefixes indeed low-drift?
        b2f_results["manipulation_check_spearman_drift_vs_checkpoint"] = spearman(
            takeover["early_drift"].to_numpy(), takeover["checkpoint_step"].to_numpy()
        )

        # OPD comparison group at matched absolute depths
        comparison = []
        for db, b2f_group in takeover.groupby("depth_bucket"):
            opd_at_depth = opd[opd["depth_bucket"] == db]
            opd_traj = (
                opd_at_depth.groupby("run_uid")
                .agg(early_drift=("score", "mean"), failed=("failed", "first"))
                .reset_index()
            )
            if len(b2f_group) < 5 or len(opd_traj) < 5:
                continue
            comparison.append(
                {
                    "depth_bucket": str(db),
                    "b2f_n": len(b2f_group),
                    "b2f_mean_drift": float(b2f_group["early_drift"].mean()),
                    "b2f_failure_rate": float(b2f_group["failed"].mean()),
                    "opd_n": len(opd_traj),
                    "opd_mean_drift": float(opd_traj["early_drift"].mean()),
                    "opd_failure_rate": float(opd_traj["failed"].mean()),
                }
            )
        b2f_results["depth_matched_cells"] = comparison

        # Within all deep cells, does drift still predict failure?
        combined = pd.concat(
            [
                takeover[["early_drift", "failed"]],
                opd.groupby("run_uid")
                .agg(early_drift=("score", "mean"), failed=("failed", "first"))
                .reset_index()[["early_drift", "failed"]],
            ],
            ignore_index=True,
        )
        if combined["failed"].nunique() == 2:
            b2f_results["auc_drift_predicts_failure_pooled"] = auc(
                combined["early_drift"].to_numpy(), combined["failed"].to_numpy()
            )

    results = {
        "score_level": score_level,
        "n_student_trajectories": int(students["run_uid"].nunique()),
        "drift_auc_within_depth_bucket": drift_auc_by_depth,
        "depth_auc_within_drift_quartile": depth_auc_by_drift_q,
        "failure_heatmap": heatmap.to_dict(orient="records"),
        "b2f_natural_experiment": b2f_results,
    }

    plt = get_pyplot()
    if plt is not None and not heatmap.empty:
        pivot = heatmap.pivot(index="depth_bucket", columns="drift_q", values="failure_rate")
        fig, ax = plt.subplots(figsize=(6, 4))
        im = ax.imshow(pivot.to_numpy(dtype=float), cmap="viridis", aspect="auto", vmin=0, vmax=1)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([f"q{c}" for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("drift quartile")
        ax.set_ylabel("depth bucket")
        ax.set_title("Exp3: failure rate by (depth, drift)")
        fig.colorbar(im, ax=ax, label="failure rate")
        save_fig(plt, fig, directory, "failure_heatmap")

    write_results(root, "exp3", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--score-level", default="L3")
    args = parser.parse_args()
    run(root=args.root, score_level=args.score_level)


if __name__ == "__main__":
    main()
