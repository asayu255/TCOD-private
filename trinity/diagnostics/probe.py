# -*- coding: utf-8 -*-
"""Train teacher-vs-student discriminator probes on frozen embeddings.

For each abstraction level, trains a logistic-regression probe (torch; no
sklearn dependency) on task-held-out splits, reports AUC with trajectory-
cluster bootstrap CIs (globally and per training-step/depth cell), plus:

* a length-control probe (text length + response tokens only) per level —
  the leakage floor for "the probe is reading length, not content";
* a bag-of-facts probe for L5 (hashed fact strings) — separates "symbolic
  state differs" from "fact rendering differs".

Outputs:
    {out}/probes/auc.csv
    {out}/probes/scores.parquet   (example_id, level, score) — consumed by Exp2/3
    {out}/probes/{level}.pt
"""
import argparse
import csv
import hashlib
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from trinity.diagnostics.metrics import auc, cluster_bootstrap_auc_ci

FACTS_HASH_DIM = 4096


def _val_split_mask(game_files: Sequence[str], frac: float = 0.1) -> np.ndarray:
    """Deterministic within-train validation split by game_file."""
    return np.array(
        [
            int(hashlib.sha1(f"val:{g}".encode("utf-8")).hexdigest(), 16) % 100
            < int(frac * 100)
            for g in game_files
        ]
    )


def _train_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    hidden: int = 0,
    epochs: int = 200,
    lr: float = 1e-2,
    weight_decay: float = 1e-3,
    seed: int = 0,
    device: str = "cpu",
):
    import torch

    torch.manual_seed(seed)
    dim = x_train.shape[1]
    if hidden > 0:
        model = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1)
        )
    else:
        model = torch.nn.Linear(dim, 1)
    model.to(device)

    n_pos = max(int(y_train.sum()), 1)
    n_neg = max(len(y_train) - n_pos, 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    xt = torch.tensor(x_train, dtype=torch.float32, device=device)
    yt = torch.tensor(y_train, dtype=torch.float32, device=device).unsqueeze(1)
    xv = torch.tensor(x_val, dtype=torch.float32, device=device)

    best_state = None
    best_val_auc = -1.0
    patience, bad_epochs = 20, 0
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(xt), yt)
        loss.backward()
        optimizer.step()

        if len(x_val) > 0 and len(np.unique(y_val)) == 2:
            model.eval()
            with torch.no_grad():
                val_scores = model(xv).squeeze(1).cpu().numpy()
            val_auc = auc(val_scores, y_val)
            if val_auc is not None and val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _score(model, x: np.ndarray, device: str = "cpu", batch_size: int = 8192) -> np.ndarray:
    import torch

    out = np.empty(len(x), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            xb = torch.tensor(x[start : start + batch_size], dtype=torch.float32, device=device)
            out[start : start + len(xb)] = model(xb).squeeze(1).cpu().numpy()
    return out


def _facts_features(facts_column) -> np.ndarray:
    x = np.zeros((len(facts_column), FACTS_HASH_DIM), dtype=np.float32)
    for i, facts in enumerate(facts_column):
        if facts is None or (isinstance(facts, float) and np.isnan(facts)):
            continue
        for fact in facts:
            j = int(hashlib.sha1(str(fact).encode("utf-8")).hexdigest(), 16) % FACTS_HASH_DIM
            x[i, j] = 1.0
    return x


def _eval_cell(
    scores: np.ndarray,
    labels: np.ndarray,
    clusters: np.ndarray,
    n_boot: int,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    value = auc(scores, labels)
    if value is None:
        return None, None, None
    lo, hi = cluster_bootstrap_auc_ci(scores, labels, clusters, n_boot=n_boot)
    return value, lo, hi


def run(
    dataset: str,
    embeddings: str,
    out: str,
    levels: Sequence[str] = ("L1", "L2", "L3", "L4", "L5"),
    probe: str = "linear",
    bootstrap: int = 1000,
    seed: int = 0,
    device: str = "cpu",
) -> None:
    import pandas as pd

    df = pd.read_parquet(dataset)
    df = df[~df["is_eval"]].reset_index(drop=True)

    npz = np.load(os.path.join(embeddings, "embeddings.npz"), allow_pickle=True)
    id_to_row = {eid: i for i, eid in enumerate(npz["ids"])}
    emb = npz["X"]

    probes_dir = os.path.join(out, "probes")
    os.makedirs(probes_dir, exist_ok=True)
    hidden = 128 if probe == "mlp" else 0

    auc_rows: List[dict] = []
    score_frames = []

    for level in levels:
        sub = df[df["level"] == level].reset_index(drop=True)
        if sub.empty:
            continue
        missing = ~sub["example_id"].isin(id_to_row)
        if missing.any():
            print(f"[probe] {level}: dropping {int(missing.sum())} rows w/o embeddings")
            sub = sub[~missing].reset_index(drop=True)
        x_all = emb[[id_to_row[e] for e in sub["example_id"]]]

        main = sub[sub["policy"].isin(["teacher", "student"])]
        train = main[main["split"] == "train"]
        test = main[main["split"] == "test"]
        if train["label"].nunique() < 2 or test["label"].nunique() < 2:
            print(f"[probe] {level}: not enough classes in train/test; skipping")
            continue

        val_mask = _val_split_mask(train["game_file"].tolist())
        tr, va = train[~val_mask], train[val_mask]
        if tr["label"].nunique() < 2:
            tr, va = train, train.iloc[0:0]

        model = _train_logistic(
            x_all[tr.index.to_numpy()],
            tr["label"].to_numpy(),
            x_all[va.index.to_numpy()],
            va["label"].to_numpy(),
            hidden=hidden,
            seed=seed,
            device=device,
        )
        import torch

        torch.save(model.state_dict(), os.path.join(probes_dir, f"{level}.pt"))

        scores_all = _score(model, x_all, device=device)
        score_frames.append(
            pd.DataFrame(
                {
                    "example_id": sub["example_id"],
                    "level": level,
                    "score": scores_all,
                }
            )
        )

        # Global AUC on the task-held-out test split
        t_idx = test.index.to_numpy()
        value, lo, hi = _eval_cell(
            scores_all[t_idx],
            test["label"].to_numpy(),
            test["run_uid"].to_numpy(),
            bootstrap,
        )
        auc_rows.append(
            {
                "level": level,
                "scope": "global",
                "step_bucket": "all",
                "depth_bucket": "all",
                "n_pos": int((test["label"] == 1).sum()),
                "n_neg": int((test["label"] == 0).sum()),
                "auc": value,
                "auc_lo": lo,
                "auc_hi": hi,
            }
        )

        # Per (step_bucket x depth_bucket) cell: students of that cell vs
        # teacher rows of the same depth (teacher step_bucket is "ref").
        students_test = test[test["label"] == 0]
        teacher_test = test[test["label"] == 1]
        for (sb, db), neg_rows in students_test.groupby(["step_bucket", "depth_bucket"]):
            pos_rows = teacher_test[teacher_test["depth_bucket"] == db]
            if len(pos_rows) < 5 or len(neg_rows) < 5:
                continue
            cell_idx = np.concatenate([pos_rows.index.to_numpy(), neg_rows.index.to_numpy()])
            cell_labels = np.concatenate(
                [np.ones(len(pos_rows), dtype=int), np.zeros(len(neg_rows), dtype=int)]
            )
            cell_clusters = np.concatenate(
                [pos_rows["run_uid"].to_numpy(), neg_rows["run_uid"].to_numpy()]
            )
            value, lo, hi = _eval_cell(
                scores_all[cell_idx], cell_labels, cell_clusters, bootstrap
            )
            auc_rows.append(
                {
                    "level": level,
                    "scope": "cell",
                    "step_bucket": sb,
                    "depth_bucket": db,
                    "n_pos": len(pos_rows),
                    "n_neg": len(neg_rows),
                    "auc": value,
                    "auc_lo": lo,
                    "auc_hi": hi,
                }
            )

        # Length-control probe: can length alone separate the classes?
        length_feats = np.stack(
            [
                sub["text_len_chars"].to_numpy(dtype=np.float64),
                sub["response_token_count"].fillna(0).to_numpy(dtype=np.float64),
            ],
            axis=1,
        )
        mu, sd = length_feats.mean(axis=0), length_feats.std(axis=0) + 1e-8
        length_feats = ((length_feats - mu) / sd).astype(np.float32)
        len_model = _train_logistic(
            length_feats[tr.index.to_numpy()],
            tr["label"].to_numpy(),
            length_feats[va.index.to_numpy()],
            va["label"].to_numpy(),
            hidden=0,
            seed=seed,
            device=device,
        )
        len_scores = _score(len_model, length_feats[t_idx], device=device)
        value, lo, hi = _eval_cell(
            len_scores, test["label"].to_numpy(), test["run_uid"].to_numpy(), bootstrap
        )
        auc_rows.append(
            {
                "level": level,
                "scope": "length_control",
                "step_bucket": "all",
                "depth_bucket": "all",
                "n_pos": int((test["label"] == 1).sum()),
                "n_neg": int((test["label"] == 0).sum()),
                "auc": value,
                "auc_lo": lo,
                "auc_hi": hi,
            }
        )

        # Bag-of-facts probe (L5 only, non-proxy rows)
        if level == "L5":
            facts_sub = sub[~sub["l5_proxy"]]
            f_main = facts_sub[facts_sub["policy"].isin(["teacher", "student"])]
            f_train = f_main[f_main["split"] == "train"]
            f_test = f_main[f_main["split"] == "test"]
            if f_train["label"].nunique() == 2 and f_test["label"].nunique() == 2:
                facts_x = _facts_features(facts_sub["facts"].tolist())
                local = {e: i for i, e in enumerate(facts_sub["example_id"])}
                f_tr_x = facts_x[[local[e] for e in f_train["example_id"]]]
                f_te_x = facts_x[[local[e] for e in f_test["example_id"]]]
                facts_model = _train_logistic(
                    f_tr_x,
                    f_train["label"].to_numpy(),
                    f_te_x[:0],
                    f_test["label"].to_numpy()[:0],
                    hidden=0,
                    seed=seed,
                    device=device,
                )
                facts_scores = _score(facts_model, f_te_x, device=device)
                value, lo, hi = _eval_cell(
                    facts_scores,
                    f_test["label"].to_numpy(),
                    f_test["run_uid"].to_numpy(),
                    bootstrap,
                )
                auc_rows.append(
                    {
                        "level": "L5_facts",
                        "scope": "global",
                        "step_bucket": "all",
                        "depth_bucket": "all",
                        "n_pos": int((f_test["label"] == 1).sum()),
                        "n_neg": int((f_test["label"] == 0).sum()),
                        "auc": value,
                        "auc_lo": lo,
                        "auc_hi": hi,
                    }
                )

        print(f"[probe] {level}: done")

    with open(os.path.join(probes_dir, "auc.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "level",
                "scope",
                "step_bucket",
                "depth_bucket",
                "n_pos",
                "n_neg",
                "auc",
                "auc_lo",
                "auc_hi",
            ],
        )
        writer.writeheader()
        writer.writerows(auc_rows)

    if score_frames:
        pd.concat(score_frames, ignore_index=True).to_parquet(
            os.path.join(probes_dir, "scores.parquet"), index=False
        )
    print(f"[probe] wrote {len(auc_rows)} AUC rows -> {probes_dir}/auc.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--levels", nargs="+", default=["L1", "L2", "L3", "L4", "L5"])
    parser.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run(
        dataset=args.dataset,
        embeddings=args.embeddings,
        out=args.out,
        levels=args.levels,
        probe=args.probe,
        bootstrap=args.bootstrap,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
