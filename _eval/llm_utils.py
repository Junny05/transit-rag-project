"""Shared helpers for every paid Gemini call in the eval pipeline:
on-disk response cache, usage/cost logging, and a hard budget guard.

Pricing is current-as-of-2026-12-01, paid tier, from https://aistudio.google.com/docs/pricing
(gemini-2.5-flash-lite and gemini-3.6-flash standard, non-batch rates). Output price includes
thinking tokens (Google bills them at the output rate, there's no separate thinking price).
"""
import hashlib
import json
import os
import time

HERE = os.path.dirname(__file__)
CACHE_DIR = os.path.join(HERE, ".cache")
USAGE_LOG = os.path.join(HERE, "usage.jsonl")
os.makedirs(CACHE_DIR, exist_ok=True)

PRICE_PER_MILLION = {
    # (input_usd, output_usd_incl_thinking)
    # gemini-2.5-flash-lite is no longer available to this account (API returns 404,
    # telling callers to use gemini-3.5-flash-lite instead) - confirmed live 2026-12-01.
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.6-flash": (0.75, 3.75),
}

WARN_BUDGET_USD = 2.50
HARD_BUDGET_USD = 4.00


class BudgetExceeded(Exception):
    pass


def _cache_key(model, prompt):
    h = hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{h}.json")


def cumulative_cost_usd():
    if not os.path.exists(USAGE_LOG):
        return 0.0
    total = 0.0
    with open(USAGE_LOG) as f:
        for line in f:
            if line.strip():
                total += json.loads(line)["cost_usd"]
    return total


def _log_usage(model, in_tok, out_tok, cost, cached, tag):
    with open(USAGE_LOG, "a") as f:
        f.write(json.dumps({
            "ts": time.time(),
            "model": model,
            "tag": tag,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cost_usd": cost,
            "cached": cached,
        }) + "\n")


def call_gemini(client, model, prompt, tag="", max_retries=5, bypass_cache_read=False,
                 return_latency=False):
    """Cached, budget-guarded, retried call to client.models.generate_content.

    Returns the response text (or (text, latency_seconds) if return_latency=True).
    Raises BudgetExceeded if the call would push cumulative spend (per usage.jsonl) past
    HARD_BUDGET_USD, before making any network call. Prints a warning once cumulative
    spend passes WARN_BUDGET_USD.

    bypass_cache_read: skip reading the cache (still writes it) - use for latency timing,
    where a cache hit would fake a near-zero latency for a repeated prompt.
    """
    cache_path = _cache_key(model, prompt)
    if not bypass_cache_read and os.path.exists(cache_path):
        cached = json.load(open(cache_path))
        _log_usage(model, 0, 0, 0.0, cached=True, tag=tag)
        return (cached["text"], 0.0) if return_latency else cached["text"]

    spent = cumulative_cost_usd()
    if spent >= HARD_BUDGET_USD:
        raise BudgetExceeded(
            f"Cumulative spend ${spent:.2f} is at/past the ${HARD_BUDGET_USD:.2f} hard "
            f"budget cap. Refusing to make more paid calls."
        )
    if spent >= WARN_BUDGET_USD:
        print(f"*** WARNING: cumulative spend ${spent:.2f} has passed the "
              f"${WARN_BUDGET_USD:.2f} checkpoint. STOP and confirm with the user before continuing. ***")

    delay = 2
    last_err = None
    t0 = time.perf_counter()
    for attempt in range(max_retries):
        try:
            t0 = time.perf_counter()
            response = client.models.generate_content(model=model, contents=prompt)
            latency = time.perf_counter() - t0
            break
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if attempt == max_retries - 1 or not any(
                s in msg for s in ("rate", "429", "resource_exhausted", "unavailable", "503")
            ):
                raise
            print(f"  retry {attempt + 1}/{max_retries} after error: {e!r}; sleeping {delay}s")
            time.sleep(delay)
            delay *= 2
    else:
        raise last_err

    usage = response.usage_metadata
    in_tok = usage.prompt_token_count or 0
    # candidates_token_count is visible output; thoughts_token_count is thinking tokens.
    # Google bills both at the output rate, so we sum them for cost purposes.
    out_visible = getattr(usage, "candidates_token_count", None) or 0
    out_thinking = getattr(usage, "thoughts_token_count", None) or 0
    out_tok = out_visible + out_thinking

    price_in, price_out = PRICE_PER_MILLION[model]
    cost = (in_tok * price_in + out_tok * price_out) / 1_000_000
    _log_usage(model, in_tok, out_tok, cost, cached=False, tag=tag)

    text = response.text
    json.dump({"text": text, "input_tokens": in_tok, "output_tokens": out_tok}, open(cache_path, "w"))
    return (text, latency) if return_latency else text


def print_running_total(tag_filter=None):
    total = 0.0
    calls = 0
    in_sum = out_sum = 0
    if os.path.exists(USAGE_LOG):
        with open(USAGE_LOG) as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if tag_filter and rec["tag"] != tag_filter:
                    continue
                total += rec["cost_usd"]
                calls += 1
                in_sum += rec["input_tokens"]
                out_sum += rec["output_tokens"]
    print(f"[usage] {calls} calls, {in_sum} input tok, {out_sum} output tok, "
          f"running cost ${total:.4f}")
    return total
