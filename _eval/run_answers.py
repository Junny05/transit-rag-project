"""Run questions through the answer model (gemini-3.6-flash, same as live main.py) for one
retrieval design, using the frozen snapshot. Cached by (model, prompt) via llm_utils, so
reruns of the same question+variant cost $0. Writes answer_results_<variant>_<split>.jsonl
(one JSON object per line, appended) with real token counts and cost per call.

Usage:
  python3 run_answers.py --variant baseline --split dev --n 20 --seed 3   # pilot
  python3 run_answers.py --variant B --split test --repeats 3             # full run
"""
import argparse
import json
import os
import random

from dotenv import load_dotenv
from google import genai
from sentence_transformers import SentenceTransformer

from eval_lib import load_snapshot, build_texts, top_k_indices, HERE
from llm_utils import call_gemini, print_running_total, BudgetExceeded, PRICE_PER_MILLION

load_dotenv("/Users/junzeke/transit-rag-project/.env")

ANSWER_MODEL = "gemini-3.6-flash"
VARIANTS = {
    "baseline": ("header_only", 1),  # exactly what main.py runs live today
    "A": ("header_desc", 1),
    "B": ("header_desc", 3),
}

PROMPT_TEMPLATE = """
    Answer the question using the context below. If the question has anything relevance to the context,
    answer it. If the question can't be answered using the context, say "I don't know".

    context = {context}
    question = {question}
    """


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS.keys())
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=None, help="pilot: sample this many questions")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--tag", default=None, help="usage.jsonl tag; defaults to answer_<variant>_<split>")
    ap.add_argument("--no-cache", action="store_true",
                     help="bypass cache reads so latency timing is real, not a cache-hit artifact")
    ap.add_argument("--only-negatives", action="store_true",
                     help="restrict to negative questions (generated_negative or ambiguity=negative)")
    ap.add_argument("--out-suffix", default="", help="appended to the output filename")
    args = ap.parse_args()

    embed_mode, k = VARIANTS[args.variant]
    tag = args.tag or f"answer_{args.variant}_{args.split}"

    snapshot = load_snapshot()
    alerts = snapshot["alerts"]
    ids = [a["id"] for a in alerts]
    texts = build_texts(alerts, embed_mode)

    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embed_model.encode(texts)
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    questions = [json.loads(l) for l in open(os.path.join(HERE, "questions.jsonl")) if l.strip()]
    questions = [q for q in questions if q["split"] == args.split]

    if args.only_negatives:
        questions = [q for q in questions
                     if q["source"] == "generated_negative" or q.get("ambiguity") == "negative"]

    if args.n is not None:
        random.seed(args.seed)
        # stratified-ish: shuffle within each category bucket, then round-robin pick
        from collections import defaultdict
        buckets = defaultdict(list)
        for q in questions:
            key = (q["source"], q.get("ambiguity", "n/a"))
            buckets[key].append(q)
        for v in buckets.values():
            random.shuffle(v)
        sample = []
        bucket_list = list(buckets.values())
        i = 0
        while len(sample) < args.n and any(bucket_list):
            b = bucket_list[i % len(bucket_list)]
            if b:
                sample.append(b.pop())
            i += 1
        questions = sample

    out_path = os.path.join(HERE, f"answer_results_{args.variant}_{args.split}{args.out_suffix}.jsonl")
    out_f = open(out_path, "a")

    for q in questions:
        qemb = embed_model.encode([q["question"]])[0]
        idx = top_k_indices(embeddings, qemb, k)
        context_ids = [ids[i] for i in idx]
        context_texts = [texts[i] for i in idx]
        context = context_texts[0] if k == 1 else "\n".join(f"- {t}" for t in context_texts)
        prompt = PROMPT_TEMPLATE.format(context=context, question=q["question"])

        for rep in range(args.repeats):
            try:
                cache_bust = "" if args.repeats == 1 else f"\n[repeat {rep}]"
                answer, latency_s = call_gemini(
                    client, ANSWER_MODEL, prompt + cache_bust, tag=tag,
                    bypass_cache_read=args.no_cache, return_latency=True,
                )
            except BudgetExceeded as e:
                print(f"STOPPING: {e}")
                out_f.close()
                return
            out_f.write(json.dumps({
                "question_id": q.get("card_id") or q["question"],
                "question": q["question"], "source": q["source"],
                "ambiguity": q.get("ambiguity"), "split": q["split"], "repeat": rep,
                "variant": args.variant, "retrieved_context_ids": context_ids,
                "expected_alert_ids": q["expected_alert_ids"], "model_answer": answer,
                "latency_s": latency_s,
            }) + "\n")
            out_f.flush()
        print(f"{args.variant} [{q['source']}/{q.get('ambiguity')}] done: {q['question'][:60]}")

    out_f.close()
    print(f"\nSaved {out_path}")
    print_running_total(tag_filter=tag)


if __name__ == "__main__":
    main()
