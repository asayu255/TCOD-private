# -*- coding: utf-8 -*-
"""Embed abstraction-level texts with a frozen encoder (with caching).

Usage:
    python -m trinity.diagnostics.embed --dataset DIR/turns.parquet \
        --model Qwen/Qwen3-Embedding-0.6B --out DIR/emb --device cuda

``--model fake`` produces deterministic hash-based vectors (used by the
offline selftest; no GPU / transformers needed).

Output: ``{out}/embeddings.npz`` with arrays ``ids`` (example_id) and ``X``
(float32, L2-normalized). Reruns embed only missing ids and merge.
"""
import argparse
import hashlib
import json
import os
from typing import List

import numpy as np

FAKE_DIM = 64


def _fake_embed(texts: List[str]) -> np.ndarray:
    vectors = np.empty((len(texts), FAKE_DIM), dtype=np.float32)
    for i, text in enumerate(texts):
        seed = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.RandomState(seed)
        v = rng.standard_normal(FAKE_DIM).astype(np.float32)
        vectors[i] = v / (np.linalg.norm(v) + 1e-8)
    return vectors


def _hf_embed(
    texts: List[str],
    model_name: str,
    device: str,
    batch_size: int,
    max_length: int,
    pooling: str,
) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModel.from_pretrained(
        model_name, torch_dtype=torch.float32 if device == "cpu" else torch.float16
    )
    model.to(device).eval()

    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            hidden = model(**enc).last_hidden_state  # [B, T, H]
            if pooling == "last":
                # padding_side=left -> last position is the last real token
                pooled = hidden[:, -1, :]
            else:  # mean over non-pad tokens
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            out[start : start + len(batch)] = pooled.float().cpu().numpy()
            if (start // batch_size) % 50 == 0:
                print(f"[embed] {start + len(batch)}/{len(texts)}")
    return out


def run(
    dataset: str,
    model: str,
    out: str,
    device: str = "cpu",
    batch_size: int = 64,
    max_length: int = 2048,
    pooling: str = "last",
) -> str:
    import pandas as pd

    df = pd.read_parquet(dataset, columns=["example_id", "text"])
    os.makedirs(out, exist_ok=True)
    npz_path = os.path.join(out, "embeddings.npz")

    cached_ids: List[str] = []
    cached_x = None
    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=True)
        cached_ids = list(data["ids"])
        cached_x = data["X"]
        print(f"[embed] found cache with {len(cached_ids)} embeddings")

    cached_set = set(cached_ids)
    todo = df[~df["example_id"].isin(cached_set)]
    if len(todo) > 0:
        texts = todo["text"].fillna("").tolist()
        if model == "fake":
            new_x = _fake_embed(texts)
        else:
            new_x = _hf_embed(texts, model, device, batch_size, max_length, pooling)
        if cached_x is not None and len(cached_ids) > 0 and cached_x.shape[1] == new_x.shape[1]:
            ids = np.array(cached_ids + todo["example_id"].tolist())
            x = np.concatenate([cached_x.astype(np.float32), new_x], axis=0)
        else:
            ids = np.array(todo["example_id"].tolist())
            x = new_x
        np.savez_compressed(npz_path, ids=ids, X=x)
        print(f"[embed] wrote {len(ids)} embeddings -> {npz_path}")
    else:
        print("[embed] cache is complete; nothing to do")

    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"model": model, "max_length": max_length, "pooling": pooling}, f, indent=2
        )
    return npz_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--pooling", choices=["last", "mean"], default="last")
    args = parser.parse_args()
    run(
        dataset=args.dataset,
        model=args.model,
        out=args.out,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        pooling=args.pooling,
    )


if __name__ == "__main__":
    main()
