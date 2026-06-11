# -*- coding: utf-8 -*-
"""Exp2: does occupancy drift LEAD the per-turn KL blow-up?

Per student trajectory, compares the onset of the drift score (probe on the
canonical occupancy level, default L3) against the onset of per-token KL.
Positive lead = drift rises first, supporting the causal ordering
"occupancy drift -> KL escalation -> failure".

Usage: python -m trinity.diagnostics.analysis.exp2_leadtime --root DIR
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
from trinity.diagnostics.leadtime import lagged_spearman, lead_time, onset
from trinity.diagnostics.metrics import sign_test_p

MIN_TEST_TRAJECTORIES = 20
MAX_LAG = 5
N_EXAMPLE_PANELS = 6


def run(
    root: str,
    score_level: str = "L3",
    persist: int = 2,
    threshold_pct: float = 95.0,
) -> dict:
    merged = merge_turn_scores(root, level=score_level)
    directory = out_dir(root, "exp2")

    teacher = merged[merged["policy"] == "teacher"]
    students = merged[merged["policy"] == "student"]
    # Prefer held-out tasks; fall back to all tasks when too few
    test_students = students[students["split"] == "test"]
    used_split = "test"
    if test_students["run_uid"].nunique() < MIN_TEST_TRAJECTORIES:
        test_students = students
        used_split = "all"

    if teacher.empty or test_students.empty:
        results = {"error": "missing teacher or student rows", "split": used_split}
        write_results(root, "exp2", results)
        return results

    theta_d = float(np.percentile(teacher["score"], threshold_pct))

    # KL threshold from the earliest training-step bucket of student turns
    kl_students = students[students["kl_per_token"].notna()]
    if kl_students.empty:
        results = {"error": "no student rows with per-turn KL", "split": used_split}
        write_results(root, "exp2", results)
        return results
    earliest_bucket = sorted(kl_students["step_bucket"].unique())[0]
    theta_k = float(
        np.percentile(
            kl_students[kl_students["step_bucket"] == earliest_bucket]["kl_per_token"],
            threshold_pct,
        )
    )

    leads, leads_failed, leads_success = [], [], []
    lag_curves = []
    examples = []
    n_drift_onset = n_kl_onset = n_traj = 0
    for run_uid, traj in test_students.groupby("run_uid"):
        traj = traj.sort_values("turn_index")
        if len(traj) < persist + 1:
            continue
        n_traj += 1
        d = traj["score"].to_numpy(dtype=np.float64)
        k = traj["kl_per_token"].to_numpy(dtype=np.float64)
        d_on = onset(d, theta_d, persist)
        k_on = onset(k, theta_k, persist)
        n_drift_onset += d_on is not None
        n_kl_onset += k_on is not None
        lead = lead_time(d, k, theta_d, theta_k, persist)
        curve = lagged_spearman(d, k, MAX_LAG)
        lag_curves.append(curve)
        if lead is not None:
            leads.append(lead)
            failed = not traj["final_reward"].iloc[0]
            (leads_failed if failed else leads_success).append(lead)
            if len(examples) < N_EXAMPLE_PANELS:
                examples.append(
                    {
                        "run_uid": run_uid,
                        "drift": d.tolist(),
                        "kl": k.tolist(),
                        "d_onset": d_on,
                        "k_onset": k_on,
                        "failed": failed,
                    }
                )

    n_pos_lead = sum(1 for x in leads if x > 0)
    n_nonzero = sum(1 for x in leads if x != 0)
    mean_lag_curve = []
    for i in range(2 * MAX_LAG + 1):
        values = [c[i] for c in lag_curves if c[i] is not None]
        mean_lag_curve.append(float(np.mean(values)) if values else None)

    results = {
        "score_level": score_level,
        "split": used_split,
        "persist": persist,
        "theta_drift": theta_d,
        "theta_kl": theta_k,
        "kl_threshold_bucket": str(earliest_bucket),
        "n_trajectories": n_traj,
        "n_with_drift_onset": int(n_drift_onset),
        "n_with_kl_onset": int(n_kl_onset),
        "n_with_both_onsets": len(leads),
        "lead_mean": float(np.mean(leads)) if leads else None,
        "lead_median": float(np.median(leads)) if leads else None,
        "n_positive_lead": n_pos_lead,
        "n_nonzero_lead": n_nonzero,
        "sign_test_p_drift_leads": sign_test_p(n_pos_lead, n_nonzero),
        "lead_mean_failed": float(np.mean(leads_failed)) if leads_failed else None,
        "lead_mean_success": float(np.mean(leads_success)) if leads_success else None,
        "lags": list(range(-MAX_LAG, MAX_LAG + 1)),
        "mean_lagged_spearman": mean_lag_curve,
    }

    plt = get_pyplot()
    if plt is not None:
        if leads:
            fig, ax = plt.subplots(figsize=(6, 4))
            bins = np.arange(min(leads) - 0.5, max(leads) + 1.5, 1)
            ax.hist(
                [leads_failed, leads_success],
                bins=bins,
                stacked=True,
                label=["failed", "succeeded"],
            )
            ax.axvline(0, color="gray", linestyle=":")
            ax.set_xlabel("lead = onset(KL) - onset(drift)  [turns]")
            ax.set_ylabel("# trajectories")
            ax.set_title("Exp2: drift-onset lead over KL-onset")
            ax.legend()
            save_fig(plt, fig, directory, "lead_histogram")

        if any(v is not None and not np.isnan(v) for v in mean_lag_curve):
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(results["lags"], mean_lag_curve, "o-")
            ax.axvline(0, color="gray", linestyle=":")
            ax.set_xlabel("lag (drift_t vs KL_{t+lag})")
            ax.set_ylabel("mean Spearman corr")
            ax.set_title("Exp2: lagged drift-KL cross-correlation")
            save_fig(plt, fig, directory, "lagged_correlation")

        if examples:
            fig, axes = plt.subplots(
                len(examples), 1, figsize=(7, 2.2 * len(examples)), sharex=False
            )
            if len(examples) == 1:
                axes = [axes]
            for ax, ex in zip(axes, examples):
                turns = range(len(ex["drift"]))
                ax.plot(turns, ex["drift"], "o-", color="C0", label="drift score")
                ax2 = ax.twinx()
                ax2.plot(turns, ex["kl"], "s--", color="C1", label="KL/token")
                if ex["d_onset"] is not None:
                    ax.axvline(ex["d_onset"], color="C0", linestyle=":")
                if ex["k_onset"] is not None:
                    ax.axvline(ex["k_onset"], color="C1", linestyle="--")
                ax.set_title(
                    f"{ex['run_uid']} ({'failed' if ex['failed'] else 'success'})",
                    fontsize=8,
                )
            save_fig(plt, fig, directory, "example_trajectories")

    write_results(root, "exp2", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--score-level", default="L3")
    parser.add_argument("--persist", type=int, default=2)
    parser.add_argument("--threshold-pct", type=float, default=95.0)
    args = parser.parse_args()
    run(
        root=args.root,
        score_level=args.score_level,
        persist=args.persist,
        threshold_pct=args.threshold_pct,
    )


if __name__ == "__main__":
    main()
