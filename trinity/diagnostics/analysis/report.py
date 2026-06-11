# -*- coding: utf-8 -*-
"""Assemble Exp1-3 results into a single markdown report.

Usage: python -m trinity.diagnostics.analysis.report --root DIR
Writes: {root}/analysis/report.md
"""
import argparse
import glob
import json
import os
from typing import Optional


def _load(root: str, name: str) -> Optional[dict]:
    path = os.path.join(root, "analysis", name, "results.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _figures(root: str, name: str) -> str:
    pngs = sorted(glob.glob(os.path.join(root, "analysis", name, "*.png")))
    return "\n".join(f"![{os.path.basename(p)}]({name}/{os.path.basename(p)})" for p in pngs)


def run(root: str) -> str:
    exp1 = _load(root, "exp1")
    exp2 = _load(root, "exp2")
    exp3 = _load(root, "exp3")

    meta = {}
    meta_path = os.path.join(root, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

    lines = ["# OMAD Phase-1 Diagnostic Report", ""]

    lines += ["## Dataset", ""]
    if meta:
        for key, value in meta.get("episode_counts", {}).items():
            lines.append(f"- {key}: {value}")
        lines.append(f"- rows: {meta.get('n_rows')}")
        lines.append(f"- L5 proxy fraction: {_fmt(meta.get('l5_proxy_frac'))}")
    lines.append("")

    # Invalid-action rates per policy (confound check)
    try:
        import pandas as pd

        turns = pd.read_parquet(
            os.path.join(root, "turns.parquet"),
            columns=["level", "policy", "invalid_action"],
        )
        turns = turns[turns["level"] == turns["level"].iloc[0]]
        lines += ["### Invalid-action rate per policy", ""]
        for policy, group in turns.groupby("policy"):
            lines.append(f"- {policy}: {group['invalid_action'].mean():.3f}")
        lines.append("")
    except Exception as e:  # noqa: BLE001
        lines.append(f"(invalid-action rates unavailable: {e})\n")

    lines += ["## Exp1: Abstraction-ladder separability", ""]
    if exp1:
        lines += ["| level | AUC | 95% CI |", "|---|---|---|"]
        for level, value in exp1.get("global_auc", {}).items():
            ci = exp1.get("global_ci", {}).get(level)
            ci_str = f"[{_fmt(ci[0])}, {_fmt(ci[1])}]" if ci else "n/a"
            lines.append(f"| {level} | {_fmt(value)} | {ci_str} |")
        lines.append("")
        derived = exp1.get("derived", {})
        for key, value in derived.items():
            lines.append(f"- {key}: {_fmt(value)}")
        warnings = exp1.get("length_control_warnings", [])
        if warnings:
            lines.append(
                f"- **WARNING**: length-control AUC > 0.6 at levels {warnings} — "
                "probe may be reading length, not content"
            )
        lines.append("")
        lines.append(_figures(root, "exp1"))
    else:
        lines.append("_not run_")
    lines.append("")

    lines += ["## Exp2: Drift lead-time over KL escalation", ""]
    if exp2 and "error" not in exp2:
        lines += [
            f"- trajectories analyzed: {exp2.get('n_trajectories')} (split: {exp2.get('split')})",
            f"- with drift onset: {exp2.get('n_with_drift_onset')}, with KL onset: "
            f"{exp2.get('n_with_kl_onset')}, with both: {exp2.get('n_with_both_onsets')}",
            f"- mean lead (turns): {_fmt(exp2.get('lead_mean'))} "
            f"(failed: {_fmt(exp2.get('lead_mean_failed'))}, "
            f"success: {_fmt(exp2.get('lead_mean_success'))})",
            f"- positive-lead trajectories: {exp2.get('n_positive_lead')}/"
            f"{exp2.get('n_nonzero_lead')} "
            f"(one-sided sign test p = {_fmt(exp2.get('sign_test_p_drift_leads'), 4)})",
            "",
            _figures(root, "exp2"),
        ]
    elif exp2:
        lines.append(f"_error: {exp2.get('error')}_")
    else:
        lines.append("_not run_")
    lines.append("")

    lines += ["## Exp3: Depth vs drift", ""]
    if exp3 and "error" not in exp3:
        lines.append("### Drift predicts failure within depth buckets")
        for db, stats in exp3.get("drift_auc_within_depth_bucket", {}).items():
            lines.append(
                f"- depth {db}: AUC = {_fmt(stats['auc_drift_predicts_failure'])} (n={stats['n']})"
            )
        lines.append("")
        lines.append("### Depth predicts failure within drift quartiles")
        for q, stats in exp3.get("depth_auc_within_drift_quartile", {}).items():
            lines.append(
                f"- drift {q}: AUC = {_fmt(stats['auc_depth_predicts_failure'])} (n={stats['n']})"
            )
        lines.append("")
        b2f = exp3.get("b2f_natural_experiment", {})
        if b2f:
            lines.append("### B2F natural experiment")
            lines.append(
                "- manipulation check (Spearman early-drift vs checkpoint depth): "
                f"{_fmt(b2f.get('manipulation_check_spearman_drift_vs_checkpoint'))}"
            )
            lines.append(
                "- pooled AUC drift->failure: "
                f"{_fmt(b2f.get('auc_drift_predicts_failure_pooled'))}"
            )
            cells = b2f.get("depth_matched_cells", [])
            if cells:
                lines += [
                    "",
                    "| depth | B2F drift | B2F fail | OPD drift | OPD fail |",
                    "|---|---|---|---|---|",
                ]
                for cell in cells:
                    lines.append(
                        f"| {cell['depth_bucket']} | {_fmt(cell['b2f_mean_drift'])} "
                        f"| {_fmt(cell['b2f_failure_rate'])} ({cell['b2f_n']}) "
                        f"| {_fmt(cell['opd_mean_drift'])} "
                        f"| {_fmt(cell['opd_failure_rate'])} ({cell['opd_n']}) |"
                    )
        lines.append("")
        lines.append(_figures(root, "exp3"))
    elif exp3:
        lines.append(f"_error: {exp3.get('error')}_")
    else:
        lines.append("_not run_")
    lines.append("")

    out_path = os.path.join(root, "analysis", "report.md")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[report] wrote {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    run(root=args.root)


if __name__ == "__main__":
    main()
