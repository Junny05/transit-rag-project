"""Compute all metrics for one split.

IMPORTANT NAMING NOTE: everything called "retrieval accuracy" below (including on headline
questions) is judged ONLY by which alert id(s) were retrieved and fed to the LLM as context -
never by reading the model's generated answer text. The model's answer text is read for
exactly two things in this whole pipeline: (1) negative questions, checking for the phrase
"i don't know"; (2) nothing else - latency is a wall-clock measurement, not a text read. No
LLM judge was used anywhere (budget). This script does NOT measure "does the final answer
sentence correctly state the fact" - it measures "did retrieval hand the model the right
alert(s) to work with." Calling that "correctness" earlier was misleading; it's retrieval
accuracy, renamed everywhere below.

Metrics:
- retrieval hit@1 / hit@3 / MRR: standard, computed at k=3 regardless of variant's context k.
- retrieval_accuracy: did ANY retrieved-context alert id fall in expected_alert_ids (headline
  categories AND line_level_vague alike - same definition, no extra pass/fail rule).
- line-level descriptive stats (line_level_vague only, not a pass/fail headline number):
  (a) any_on_line (= retrieval_accuracy for this category), (b) frac_on_line = fraction of the
  retrieved alerts that were on the right line, (c) rank of the first on-line alert among the
  retrieved context (1-indexed; null if none on-line). wrong_line_rate (did retrieval ALSO
  include an off-line alert) is kept as a separate descriptive stat only, not folded into any
  pass/fail number - it mechanically penalizes k=3 designs just by giving them more chances to
  include something off-line, so it's not a fair correctness rule.
- negative_said_dont_know: the one place the model's answer text is actually read.
- latency median/p95: wall-clock per call.

95% CIs via cluster bootstrap resampling whole source alerts (so correlated questions from the
same alert aren't treated as independent draws).

Usage: python3 compute_metrics.py --split dev
"""
import argparse
import json
import os
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer

from eval_lib import load_snapshot, build_texts, top_k_indices, HERE

VARIANTS = {"baseline": ("header_only", 1), "B": ("header_desc", 3)}
N_BOOTSTRAP = 2000
RNG_SEED = 11


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()] if os.path.exists(path) else []


def cluster_key(q_row):
    """Group by the alert(s) that define this question, so a bootstrap resample draws whole
    alerts, not individual questions. Falls back to the question text itself (singleton
    cluster) when there's no single defining alert (multi-alert handwritten, or negatives)."""
    sid = q_row.get("source_alert_id")
    if sid:
        return sid
    ids = q_row.get("expected_alert_ids") or []
    if len(ids) == 1:
        return ids[0]
    return q_row["question"]


def wilson_ci(successes, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = p + z ** 2 / (2 * n)
    margin = z * ((p * (1 - p) / n + z ** 2 / (4 * n ** 2)) ** 0.5)
    return ((center - margin) / denom, (center + margin) / denom)


def cluster_bootstrap_ci(records, value_fn, n_boot=N_BOOTSTRAP, seed=RNG_SEED):
    """records: list of (cluster_key, item). value_fn(items) -> float for a list of items.
    Resamples clusters with replacement, pools their items, recomputes value_fn."""
    by_cluster = defaultdict(list)
    for ck, item in records:
        by_cluster[ck].append(item)
    clusters = list(by_cluster.values())
    if not clusters:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    point = value_fn([item for items in clusters for item in items])
    boots = []
    n = len(clusters)
    for _ in range(n_boot):
        idxs = rng.integers(0, n, size=n)
        pooled = [item for i in idxs for item in clusters[i]]
        boots.append(value_fn(pooled))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return (point, lo, hi)


def rate_fn(items):
    return sum(items) / len(items) if items else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    args = ap.parse_args()

    snapshot = load_snapshot()
    alerts = snapshot["alerts"]
    ids = [a["id"] for a in alerts]

    questions = {q["question"]: q for q in load_jsonl(os.path.join(HERE, "questions.jsonl"))}

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    report = {}
    for variant, (embed_mode, _k) in VARIANTS.items():
        texts = build_texts(alerts, embed_mode)
        embeddings = embed_model.encode(texts)

        results_path = os.path.join(HERE, f"answer_results_{variant}_{args.split}.jsonl")
        rows = load_jsonl(results_path)

        # ---- retrieval: hit@1, hit@3, MRR (always computed at k=3, regardless of the
        # variant's context k) ----
        retrieval_records = defaultdict(list)  # category -> list of (cluster, (hit1,hit3,rr))
        for row in rows:
            q = questions[row["question"]]
            expected = set(row["expected_alert_ids"])
            if not expected:
                continue  # retrieval metrics undefined for negatives (nothing to retrieve)
            qemb = embed_model.encode([row["question"]])[0]
            idx3 = top_k_indices(embeddings, qemb, 3)
            top3_ids = [ids[i] for i in idx3]
            hit1 = top3_ids[0] in expected
            hit3 = any(i in expected for i in top3_ids)
            rr = 0.0
            for rank, aid in enumerate(top3_ids, start=1):
                if aid in expected:
                    rr = 1.0 / rank
                    break
            cat = (row["source"], row.get("ambiguity") or "n/a")
            ck = cluster_key(q)
            retrieval_records[cat].append((ck, (hit1, hit3, rr)))

        # ---- retrieval accuracy (was mislabeled "correctness") ----
        # Judged ONLY by retrieved-context alert ids vs expected_alert_ids. The model's
        # generated answer TEXT is never read here - only for negatives (below) and never
        # for pass/fail scoring of a positive question.
        retrieval_accuracy_records = defaultdict(list)
        wrong_line_records = defaultdict(list)       # descriptive only, not pass/fail
        frac_on_line_records = defaultdict(list)     # descriptive: fraction of retrieved on-line
        rank_first_on_line_records = defaultdict(list)  # descriptive: 1-indexed rank, or None
        negative_records = defaultdict(list)
        latency_records = defaultdict(list)

        for row in rows:
            expected = set(row["expected_alert_ids"])
            retrieved_list = row["retrieved_context_ids"]
            retrieved = set(retrieved_list)
            cat = (row["source"], row.get("ambiguity") or "n/a")
            q = questions[row["question"]]
            ck = cluster_key(q)
            latency_records[cat].append((ck, row["latency_s"]))

            if row["source"] == "generated_negative" or row.get("ambiguity") == "negative":
                said_dont_know = "i don't know" in row["model_answer"].lower() or \
                                  "i don't know" in row["model_answer"].lower().replace("’", "'")
                negative_records[cat].append((ck, said_dont_know))
                continue

            if not expected:
                continue

            overlap = bool(retrieved & expected)  # any_on_line
            off_target = bool(retrieved - expected)  # descriptive only now, see module docstring

            retrieval_accuracy_records[cat].append((ck, overlap))

            if row.get("ambiguity") == "line_level_vague":
                wrong_line_records[cat].append((ck, off_target))
                frac_on_line = sum(1 for r in retrieved_list if r in expected) / len(retrieved_list)
                frac_on_line_records[cat].append((ck, frac_on_line))
                rank = next((i + 1 for i, r in enumerate(retrieved_list) if r in expected), None)
                if rank is not None:
                    rank_first_on_line_records[cat].append((ck, rank))

        HEADLINE_CATS = {
            ("generated", "specific_unique"), ("generated", "station_expanded"),
            ("generated", "line_expanded"), ("handwritten", "station"),
        }

        def add_headline(records_dict):
            records_dict["HEADLINE"] = [r for cat in HEADLINE_CATS for r in records_dict.get(cat, [])]

        for rd in (retrieval_records, retrieval_accuracy_records, latency_records):
            add_headline(rd)

        def summarize(records_dict, label):
            out = {}
            for cat, recs in records_dict.items():
                flat = [(ck, 1.0 if isinstance(v, bool) and v else (v if not isinstance(v, bool) else 0.0))
                        for ck, v in recs]
                if label == "latency":
                    vals = [v for _, v in recs]
                    out[cat] = {
                        "n": len(vals),
                        "median_s": float(np.median(vals)) if vals else None,
                        "p95_s": float(np.percentile(vals, 95)) if vals else None,
                    }
                elif label == "mean":
                    vals = [v for _, v in recs]
                    out[cat] = {"n": len(vals), "mean": float(np.mean(vals)) if vals else None}
                else:
                    point, lo, hi = cluster_bootstrap_ci(flat, rate_fn)
                    out[cat] = {"n": len(recs), "rate": point, "ci95": [lo, hi]}
            return out

        report[variant] = {
            "retrieval_hit1": summarize({c: [(ck, h1) for ck, (h1, h3, rr) in v] for c, v in retrieval_records.items()}, "rate"),
            "retrieval_hit3": summarize({c: [(ck, h3) for ck, (h1, h3, rr) in v] for c, v in retrieval_records.items()}, "rate"),
            "retrieval_mrr": summarize({c: [(ck, rr) for ck, (h1, h3, rr) in v] for c, v in retrieval_records.items()}, "rate"),
            "retrieval_accuracy": summarize(retrieval_accuracy_records, "rate"),
            "line_level_frac_on_line": summarize(frac_on_line_records, "mean"),
            "line_level_rank_first_on_line": summarize(rank_first_on_line_records, "mean"),
            "wrong_line_rate_DESCRIPTIVE_ONLY": summarize(wrong_line_records, "rate"),
            "negative_said_dont_know": summarize(negative_records, "rate"),
            "latency": summarize(latency_records, "latency"),
        }

    def stringify_keys(obj):
        if isinstance(obj, dict):
            return {("|".join(k) if isinstance(k, tuple) else k): stringify_keys(v) for k, v in obj.items()}
        return obj

    out_path = os.path.join(HERE, f"metrics_{args.split}.json")
    with open(out_path, "w") as f:
        json.dump(stringify_keys(report), f, indent=2, default=str)
    print(f"Wrote {out_path}")

    # print compact text report
    for variant, m in report.items():
        print(f"\n=== {variant} ({args.split}) ===")
        for metric_name, cats in m.items():
            print(f" {metric_name}:")
            for cat, stats in cats.items():
                print(f"   {cat}: {stats}")


if __name__ == "__main__":
    main()
