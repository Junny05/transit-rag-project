"""Find near-duplicate questions (same meaning, different wording) among the generated set,
using cosine similarity of all-MiniLM-L6-v2 embeddings (same model the app uses for retrieval,
no API cost - runs locally). Report only; doesn't modify questions.jsonl.
"""
import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from eval_lib import HERE

QUESTIONS_PATH = os.path.join(HERE, "questions.jsonl")
SIM_THRESHOLD = 0.92


def main():
    rows = [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]
    generated = [r for r in rows if r["source"] in ("generated", "generated_vague")]
    questions = [r["question"] for r in generated]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(questions, normalize_embeddings=True)
    sims = emb @ emb.T

    pairs = []
    n = len(questions)
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= SIM_THRESHOLD:
                pairs.append((sims[i, j], i, j))
    pairs.sort(reverse=True)

    print(f"Checked {n} generated questions, threshold cosine >= {SIM_THRESHOLD}")
    print(f"Near-duplicate pairs found: {len(pairs)}")

    involved = set()
    for sim, i, j in pairs:
        involved.add(i)
        involved.add(j)
    print(f"Distinct questions involved in at least one near-duplicate pair: {len(involved)}")

    print("\nTop 15 closest pairs:")
    for sim, i, j in pairs[:15]:
        same_alert = generated[i].get("source_alert_id") == generated[j].get("source_alert_id")
        print(f"  {sim:.3f} [{'same' if same_alert else 'DIFF'} alert] "
              f"{questions[i]!r}  <->  {questions[j]!r}")


if __name__ == "__main__":
    main()
