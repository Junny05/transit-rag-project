"""Retrieval-only metrics (hit@1/hit@3/MRR/retrieval_accuracy + line-level descriptive stats)
for ALL questions in a split, computed purely from local embeddings - no LLM calls, $0 cost.
Used for the test split per the budget plan: we don't call the answer model for every test
question, but we can still get full-coverage retrieval numbers for free.
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

from eval_lib import load_snapshot, build_texts, top_k_indices, HERE
from compute_metrics import cluster_key, cluster_bootstrap_ci, rate_fn, VARIANTS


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

    report = {}
    for variant, (embed_mode, _k) in VARIANTS.items():
        texts = build_texts(alerts, embed_mode)
        embeddings = embed_model.encode(texts)

        records = defaultdict(list)
        frac_on_line = defaultdict(list)
        rank_first = defaultdict(list)
        for q, qemb in zip(questions, q_embs):
            expected = set(q["expected_alert_ids"])
            idx3 = top_k_indices(embeddings, qemb, 3)
            top3_ids = [ids[i] for i in idx3]
            hit1 = top3_ids[0] in expected
            hit3 = any(i in expected for i in top3_ids)
            rr = 0.0
            for rank, aid in enumerate(top3_ids, start=1):
                if aid in expected:
                    rr = 1.0 / rank
                    break
            cat = (q["source"], q.get("ambiguity") or "n/a")
            ck = cluster_key(q)
            records[cat].append((ck, (hit1, hit3, rr)))
            if q.get("ambiguity") == "line_level_vague":
                frac_on_line[cat].append((ck, sum(1 for i in top3_ids if i in expected) / len(top3_ids)))
                r = next((i + 1 for i, aid in enumerate(top3_ids) if aid in expected), None)
                if r is not None:
                    rank_first[cat].append((ck, r))

        HEADLINE_CATS = {
            ("generated", "specific_unique"), ("generated", "station_expanded"),
            ("generated", "line_expanded"), ("handwritten", "station"),
        }
        records["HEADLINE"] = [r for cat in HEADLINE_CATS for r in records.get(cat, [])]

        def summarize_rate(key_idx):
            out = {}
            for cat, v in records.items():
                flat = [(ck, tup[key_idx]) for ck, tup in v]
                point, lo, hi = cluster_bootstrap_ci(flat, rate_fn)
                out[cat] = {"n": len(v), "rate": point, "ci95": [lo, hi]}
            return out

        def summarize_mean(d):
            out = {}
            for cat, v in d.items():
                vals = [x for _, x in v]
                out[cat] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None}
            return out

        report[variant] = {
            "retrieval_hit1": summarize_rate(0),
            "retrieval_hit3": summarize_rate(1),
            "retrieval_mrr": summarize_rate(2),
            "retrieval_accuracy": summarize_rate(0),  # same definition as hit1: any on-line
            "line_level_frac_on_line": summarize_mean(frac_on_line),
            "line_level_rank_first_on_line": summarize_mean(rank_first),
        }

    def stringify_keys(obj):
        if isinstance(obj, dict):
            return {("|".join(k) if isinstance(k, tuple) else k): stringify_keys(v) for k, v in obj.items()}
        return obj

    out_path = os.path.join(HERE, f"retrieval_only_{args.split}.json")
    json.dump(stringify_keys(report), open(out_path, "w"), indent=2, default=str)
    print(f"Wrote {out_path} ({len(questions)} questions, $0 cost - local embeddings only)")
    for variant, m in report.items():
        print(f"\n=== {variant} ({args.split}) ===")
        for metric_name, cats in m.items():
            print(f" {metric_name}:")
            for cat, stats in cats.items():
                print(f"   {cat}: {stats}")


if __name__ == "__main__":
    main()
