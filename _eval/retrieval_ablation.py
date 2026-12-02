"""2x2 ablation, $0 cost (local embeddings only): embedding text (header_only vs header_desc)
x k (1 vs 3), isolating the effect of each. hit@1 is exactly the k=1 metric; hit@3 is exactly
the k=3 metric (same ranking, just how many of the top are checked) - so this table doesn't
need separate retrieval runs, just a clean presentation of hit@1/hit@3 by embedding mode,
pooled over all non-negative questions in a split.
"""
import argparse
import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from eval_lib import load_snapshot, build_texts, top_k_indices, HERE
from compute_metrics import cluster_key, cluster_bootstrap_ci, rate_fn

EMBED_MODES = ["header_only", "header_desc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    args = ap.parse_args()

    snapshot = load_snapshot()
    alerts = snapshot["alerts"]
    ids = [a["id"] for a in alerts]

    questions = [json.loads(l) for l in open(os.path.join(HERE, "questions.jsonl")) if l.strip()]
    questions = [q for q in questions if q["split"] == args.split and q["expected_alert_ids"]]

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    q_embs = embed_model.encode([q["question"] for q in questions])

    print(f"\n=== Retrieval ablation ({args.split}, n={len(questions)} non-negative questions, $0 cost) ===")
    print(f"{'embed_mode':14s} {'hit@1 (k=1)':28s} {'hit@3 (k=3)':28s}")
    for embed_mode in EMBED_MODES:
        texts = build_texts(alerts, embed_mode)
        embeddings = embed_model.encode(texts)
        hit1_recs, hit3_recs = [], []
        for q, qemb in zip(questions, q_embs):
            expected = set(q["expected_alert_ids"])
            idx3 = top_k_indices(embeddings, qemb, 3)
            top3_ids = [ids[i] for i in idx3]
            ck = cluster_key(q)
            hit1_recs.append((ck, top3_ids[0] in expected))
            hit3_recs.append((ck, any(i in expected for i in top3_ids)))
        p1, lo1, hi1 = cluster_bootstrap_ci(hit1_recs, rate_fn)
        p3, lo3, hi3 = cluster_bootstrap_ci(hit3_recs, rate_fn)
        print(f"{embed_mode:14s} {p1:.3f} [{lo1:.3f},{hi1:.3f}]{'':8s} {p3:.3f} [{lo3:.3f},{hi3:.3f}]")


if __name__ == "__main__":
    main()
