# -*- coding: utf-8 -*-
"""Exp1: abstraction-ladder separability.

At which abstraction level can a probe separate teacher from student states?
Decomposes the drift into:
    rendering_drift   = AUC(L1) - AUC(L2)   (prompt/CoT surface)
    stylistic_leakage = AUC(L2) - AUC(L3)   (action phrasing style)
    semantic_drift    = AUC(L5)             (gold symbolic state)

Usage: python -m trinity.diagnostics.analysis.exp1_separability --root DIR
"""
import argparse
import os

from trinity.diagnostics.analysis.common import (
    get_pyplot,
    out_dir,
    save_fig,
    write_results,
)

LEVEL_ORDER = ["L1", "L2", "L3", "L4", "L5", "L5_facts"]
LENGTH_CONTROL_WARN = 0.6


def run(root: str) -> dict:
    import pandas as pd

    auc_df = pd.read_csv(os.path.join(root, "probes", "auc.csv"))
    directory = out_dir(root, "exp1")

    global_rows = auc_df[auc_df["scope"] == "global"].set_index("level")
    global_auc = {
        level: float(global_rows.loc[level, "auc"])
        for level in LEVEL_ORDER
        if level in global_rows.index and pd.notna(global_rows.loc[level, "auc"])
    }

    length_rows = auc_df[auc_df["scope"] == "length_control"].set_index("level")
    length_auc = {
        level: float(length_rows.loc[level, "auc"])
        for level in length_rows.index
        if pd.notna(length_rows.loc[level, "auc"])
    }
    length_warnings = [
        level for level, value in length_auc.items() if value > LENGTH_CONTROL_WARN
    ]

    derived = {}
    if "L1" in global_auc and "L2" in global_auc:
        derived["rendering_drift"] = global_auc["L1"] - global_auc["L2"]
    if "L2" in global_auc and "L3" in global_auc:
        derived["stylistic_leakage"] = global_auc["L2"] - global_auc["L3"]
    if "L5" in global_auc:
        derived["semantic_drift_auc"] = global_auc["L5"]
    if "L5_facts" in global_auc:
        derived["semantic_drift_facts_auc"] = global_auc["L5_facts"]

    # Per training-step bucket: n-weighted mean of cell AUCs over depth buckets
    cells = auc_df[(auc_df["scope"] == "cell") & auc_df["auc"].notna()].copy()
    by_step = {}
    if not cells.empty:
        cells["n"] = cells["n_pos"] + cells["n_neg"]
        for (sb, level), group in cells.groupby(["step_bucket", "level"]):
            by_step.setdefault(str(sb), {})[level] = float(
                (group["auc"] * group["n"]).sum() / group["n"].sum()
            )

    results = {
        "global_auc": global_auc,
        "global_ci": {
            level: [
                float(global_rows.loc[level, "auc_lo"]),
                float(global_rows.loc[level, "auc_hi"]),
            ]
            for level in global_auc
            if pd.notna(global_rows.loc[level, "auc_lo"])
        },
        "derived": derived,
        "length_control_auc": length_auc,
        "length_control_warnings": length_warnings,
        "auc_by_step_bucket": by_step,
    }

    plt = get_pyplot()
    if plt is not None and global_auc:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        levels = [lv for lv in LEVEL_ORDER if lv in global_auc]
        values = [global_auc[lv] for lv in levels]
        ax.plot(levels, values, "o-", label="global (test split)", linewidth=2)
        for level in levels:
            row = global_rows.loc[level]
            if pd.notna(row["auc_lo"]):
                ax.errorbar(
                    [level],
                    [row["auc"]],
                    yerr=[[row["auc"] - row["auc_lo"]], [row["auc_hi"] - row["auc"]]],
                    fmt="none",
                    color="C0",
                    capsize=3,
                )
        for sb, level_aucs in sorted(by_step.items()):
            xs = [lv for lv in LEVEL_ORDER if lv in level_aucs]
            ax.plot(xs, [level_aucs[lv] for lv in xs], "s--", alpha=0.5, label=f"step {sb}")
        ax.axhline(0.5, color="gray", linestyle=":")
        ax.set_xlabel("abstraction level")
        ax.set_ylabel("teacher-vs-student AUC")
        ax.set_title("Exp1: separability across the abstraction ladder")
        ax.legend(fontsize=7)
        save_fig(plt, fig, directory, "auc_ladder")

    write_results(root, "exp1", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    run(root=args.root)


if __name__ == "__main__":
    main()
