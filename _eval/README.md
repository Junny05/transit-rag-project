# Transit Alert RAG evaluation

Replaces an earlier 30-question, hand-graded eval (21/30 correct) with a larger, reproducible
one. All numbers below are measured, with the exact commands to reproduce them. Total spend:
**$1.8732** of a $4 hard budget cap (logged per-call in `usage.jsonl`).

## Method

### 1. Frozen snapshot
`snapshot.py` fetches the live MTA GTFS-realtime subway-alerts feed once and saves it to
`snapshot.json` (205 alerts, fetched 2026-11-24 - Thanksgiving week). All evaluation runs
against this one frozen snapshot, not the live feed, so results are reproducible. The live
service (`app/gtfs_feed.py`'s `get_current_alerts()`) can load from it instead of the live
feed via `ALERTS_SNAPSHOT_FILE=<path>`.

### 2. Question generation and labeling
- `generate_questions.py --all`: for each of the 205 alerts, `gemini-3.5-flash-lite` writes
  2-3 rider-style questions, labeled with that alert's id. 24 out-of-scope/no-alert negatives
  are handwritten (other transit systems, lines/stations with no alert in this snapshot,
  questions unrelated to alerts).
- `expand_ambiguity.py`: for each generated question, checks whether OTHER alerts in the
  snapshot could also correctly answer it (same named station, or same line with no station
  named), and either adds them as acceptable alternates or routes the question into a separate
  `line_level_vague` category (see Metrics below) rather than silently dropping it. System-wide
  notices (alerts listing >=10 of ~24 routes - there are exactly 2 in this snapshot: a
  Thanksgiving-schedule notice and a parade entrance-closure notice) are excluded from this
  expansion in both directions, since route-sharing with a system-wide alert isn't a
  meaningful "this line" signal.
- `make_scenario_cards.py` + `write_questions.py`: 60 short commute scenarios built from the
  snapshot's real routes/stations (25 vague, 15 station-specific, 20 out-of-scope), from which
  a human wrote 36 questions by hand (no LLM wrote the question text) - picking which real
  candidate alert(s), if any, answer each one.
- `assign_split.py` / `write_questions.py`: dev/test split assigned by hashing the defining
  alert id (so sibling questions from the same alert never land in different splits) - 60/40
  dev-heavy for generated questions, ~55% test-weighted for handwritten questions.

Final question set: 637 questions (`questions.jsonl`), frozen after the label fixes below.

| source | category | dev | test |
|---|---|---|---|
| generated | specific_unique | 5 | 19 |
| generated | station_expanded | 68 | 46 |
| generated | line_expanded | 12 | 14 |
| generated_vague | line_level_vague | 233 | 180 |
| generated_negative | - | 13 | 11 |
| handwritten | vague | 5 | 9 |
| handwritten | station | 5 | 6 |
| handwritten | negative | 5 | 6 |
| **total** | | **346** | **291** |

### 3. Label fixes applied before freezing `questions.jsonl`
- System-wide alerts excluded from route-based expansion (above): 424 questions' labels
  changed as a result (11 moved to `specific_unique`, -3 from `line_expanded`, -8 from
  `line_level_vague`, net zero - see commit history / conversation for the exact transition
  table).
- A 30-question spot-check sample (`spot_check_sample.jsonl`) was prepared for manual label
  verification but was never filled in - **label error rate is not measured**, not assumed zero.

## Models and cost

| step | model | cost (per 1M tokens, in/out incl. thinking) |
|---|---|---|
| question generation | `gemini-3.5-flash-lite` | $0.30 / $2.50 |
| answers (live app's model, unchanged) | `gemini-3.6-flash` | $0.75 / $3.75 (through 2026-12-31; $1.50/$7.50 after) |

Pricing confirmed live from `aistudio.google.com/docs/pricing`, 2026-12-01. The originally
planned `gemini-2.5-flash-lite` returned API error 404 ("no longer available to new users");
`gemini-3.5-flash-lite` was used instead.

Every call is logged to `usage.jsonl` (model, tag, input/output tokens including thinking
tokens, cost, cache hit/miss) and cached on disk keyed by `(model, prompt)`, so re-running any
script is free. A hard budget guard refuses further calls past $4; a warning prints past $2.50.

**Cost per 100 answer-model questions**: baseline $0.1505, B $0.2421 (B costs ~60% more per
call because its 3-alert context is longer, and because its answers draw more "thinking"
tokens - these are billed at the output rate and dwarf the visible answer text; a single
~35-token visible answer was observed billed for over 1,000 output tokens).

Given the live app's default (thinking-enabled) answer model, the full matrix (637 questions
x 2 designs x 3 repeats) would have cost ~$7, over budget. Rather than disable thinking
(which would no longer reflect the live app's real behavior/latency), repeats were dropped to
1 for dev (full 346 x 2 = 692 calls), and the test split was restricted further: retrieval
metrics for all 291 test questions were computed locally from embeddings only ($0 - retrieval
doesn't require calling the LLM), and the answer model was called only for the 17 test
negatives and a 100-question stratified latency sample, per variant.

## Designs compared

- **baseline** (what `main.py` runs live today): embeds alert `header_text` only, retrieves
  top-1, feeds it to the LLM as a single string.
- **B**: embeds `header_text + " " + description_text`, retrieves top-3, feeds them as a
  bulleted list.

Every difference between the two: the embedded alert text, k (1 vs 3), and the context
formatting in the prompt. Same embedding model, same LLM, same prompt template otherwise.

## Metrics

**"Retrieval accuracy" is the correct name for what was previously (incorrectly) called
"correctness" in an earlier draft of this eval.** It is judged ENTIRELY by which alert id(s)
the retrieval step fed to the LLM as context, matched against the question's labeled
`expected_alert_ids` - never by reading the model's generated answer text. The model's answer
text is read for exactly one purpose anywhere in this pipeline: checking for the phrase
"I don't know" on negative (no-answer) questions. No LLM judge was used (all borderline cases
- zero of them - would have needed one; none arose because retrieval-id matching resolved
every case unambiguously).

- **hit@1 / hit@3 / MRR**: standard retrieval metrics, always computed at k=3 regardless of a
  design's context k, from local embeddings (no LLM calls, $0).
- **retrieval_accuracy**: did any retrieved-context alert id fall in `expected_alert_ids`.
  Same definition for headline and `line_level_vague` questions - there is no separate
  pass/fail "wrong-line" rule folded into this number (see below).
- **line_level_vague** (421 of 637 questions - generated questions whose line had >4 other
  alerts, so a bare "is the X line ok" can't be pinned to one alert): scored with the SAME
  `retrieval_accuracy` definition as headline, plus three purely descriptive stats that are
  NOT pass/fail: fraction of retrieved alerts on the right line, rank of the first on-line
  alert, and the wrong-line rate (retrieved an off-line alert too). An earlier draft of this
  eval used "on-line AND no off-line alert" as a pass/fail rule for this category - that was
  dropped because it mechanically penalizes a k=3 design just for having 3 chances to include
  something off-line, not because it retrieves worse.
- **negative_said_dont_know**: the one place answer text is read - did the model say
  "I don't know" on a question with no correct alert in the snapshot.
- **latency**: wall-clock per call, median and p95. Latency-measuring calls bypass the
  on-disk cache (`--no-cache`), confirmed via `usage.jsonl`'s `cached` field (0 cache hits
  across all 366+117 calls per variant) - otherwise a cached repeat would fake a near-zero
  latency.
- **95% CIs**: cluster bootstrap (2000 resamples) resampling whole *source alerts*, not
  individual questions, since multiple questions from the same alert aren't independent draws.

Point estimates (hit@1/hit@3/MRR/retrieval_accuracy rates) reproduce exactly across reruns.
Bootstrap confidence interval bounds reproduce to about +/-0.001 across different numpy
versions, even with the same fixed random seed - use `_eval/requirements.txt` (pinned) for
exact CI-bound reproduction.

### Retrieval ablation (embedding text x k, $0 cost)

Pools ALL non-negative questions in a split (not just headline - includes `line_level_vague`,
which dominates by count: 233/323 on dev, 180/271 on test), isolating the effect of the
embedded alert text from the effect of k:

| split | embed_mode | hit@1 (=k1) | hit@3 (=k3) |
|---|---|---|---|
| dev | header_only | 0.464 [0.400, 0.529] | 0.594 [0.533, 0.655] |
| dev | header_desc | 0.387 [0.330, 0.446] | 0.557 [0.502, 0.614] |
| test | header_only | 0.498 [0.424, 0.571] | 0.668 [0.599, 0.731] |
| test | header_desc | 0.443 [0.375, 0.512] | 0.601 [0.539, 0.663] |

Both effects reproduce across splits: embedding the description text costs ~6pp of hit@1;
going k=1->k=3 gains ~13-17pp of hit@3. Because this pool is dominated by `line_level_vague`
questions, these numbers differ from (and shouldn't be confused with) the narrower HEADLINE
numbers below.

## Results: dev vs. test, both designs

| metric | variant | dev | test |
|---|---|---|---|
| HEADLINE retrieval_accuracy (n=88 / 83) | baseline | 0.386 [0.277, 0.494] | 0.542 [0.419, 0.667] |
| | B | 0.420 [0.305, 0.531] | 0.434 [0.322, 0.550] |
| HEADLINE hit@1 / hit@3 / MRR | baseline | 0.386 / 0.455 / 0.419 | 0.542 / 0.675 / 0.604 |
| | B | 0.318 / 0.420 / 0.360 | 0.434 / 0.590 / 0.502 |
| line_level_vague retrieval_accuracy (n=233 / 180) | baseline | 0.494 [0.428, 0.563] | 0.467 [0.382, 0.548] |
| | B | 0.609 [0.541, 0.679] | 0.467 [0.386, 0.552] |
| ...fraction of retrieved on-line (descriptive) | baseline | 0.494 | 0.391 |
| | B | 0.362 | 0.372 |
| ...wrong-line rate (descriptive, NOT pass/fail) | baseline | 0.506 | - |
| | B | 0.871 | - |
| generated_negative said "I don't know" | baseline | 0.923 [0.769, 1.0] (n=13) | 1.000 [1.0, 1.0] (n=11) |
| | B | 0.846 [0.615, 1.0] (n=13) | 1.000 [1.0, 1.0] (n=11) |
| handwritten negative said "I don't know" | baseline | 0.600 [0.2, 1.0] (n=5) | 0.833 [0.5, 1.0] (n=6) |
| | B | 0.600 [0.2, 1.0] (n=5) | 0.833 [0.5, 1.0] (n=6) |
| HEADLINE latency median / p95 | baseline | 2.247s / 5.614s (n=90) | 2.148s / 5.717s (n=56 sample) |
| | B | 2.824s / 5.613s (n=90) | 2.782s / 4.478s (n=56 sample) |

No dev/test CI pair is fully disjoint. Two point estimates moved enough to flag as worth
watching if the question set grows: baseline's HEADLINE accuracy (0.386 dev -> 0.542 test) and
B's line_level_vague accuracy (0.609 dev -> 0.467 test) - both sit at the edge of their CI
overlap. With only 88/83 and 233/180 questions per split these intervals are wide; neither
rises to a confirmed effect.

**Takeaway**: on the headline question set, baseline and B are statistically indistinguishable
on both splits. B does retrieve an on-line alert for `line_level_vague` questions somewhat
more often than baseline (hit@3-style benefit of k=3), at the cost of ~60% higher per-call
answer cost and a much higher (but, by the fairer metric, non-disqualifying) wrong-line rate.

## Limitations

- **Synthetic questions are easier than real ones.** Most generated questions are grammatical,
  on-topic, and reference the alert's actual line/station - real riders are messier (the
  handwritten set's lower accuracy and "is it running"-style context-free questions are closer
  to this reality, but there are only 36 of them).
- **The question-generation filter favors station-named questions.** Line-only questions on
  busy lines were routed to `line_level_vague` rather than the headline set (421 of 637
  questions), because this snapshot has far more alerts per busy line (up to 25) than a bare
  "is the F train ok" question can disambiguate. The headline set is disproportionately the
  easier, station-anchored subset of what riders actually ask.
- **One snapshot, one moment in time** (Thanksgiving week 2026-11-24, 205 alerts - an unusually
  alert-dense holiday period, not a representative weekday).
- **Questions from the same alert are correlated**, not independent draws - handled with the
  cluster bootstrap above, but this also means the *effective* sample size for CIs is closer
  to the number of distinct source alerts than the number of questions.
- **The headline set is small** (88 dev / 83 test questions) - confidence intervals are wide
  (often +/-10pp or more), so small differences between designs shouldn't be over-read.
- **"Retrieval accuracy" is not "answer correctness."** It measures whether retrieval handed
  the model the right alert(s), not whether the model's final sentence is factually right,
  well-hedged, or a reasonable paraphrase - no LLM judge or human read of the generated answer
  text was used for positive questions, by budget necessity.
- **30 spot-check labels were never manually verified** - the label error rate is unmeasured,
  not assumed zero.

## Reproducing

```
cd _eval
python3 snapshot.py                         # refresh snapshot.json (optional - frozen copy checked in)
python3 generate_questions.py --all         # cached after first run, $0 on rerun
python3 expand_ambiguity.py
python3 assign_split.py
python3 write_questions.py                  # interactive, handwritten questions
python3 merge_handwritten.py
python3 run_answers.py --variant baseline --split dev --no-cache
python3 run_answers.py --variant B --split dev --no-cache
python3 compute_metrics.py --split dev
python3 compute_retrieval_only.py --split test   # $0, all test questions
python3 retrieval_ablation.py --split dev
python3 retrieval_ablation.py --split test
python3 run_answers.py --variant baseline --split test --only-negatives --no-cache --out-suffix _negatives
python3 run_answers.py --variant B --split test --only-negatives --no-cache --out-suffix _negatives
python3 run_answers.py --variant baseline --split test --n 100 --seed 5 --no-cache --out-suffix _latency_sample
python3 run_answers.py --variant B --split test --n 100 --seed 5 --no-cache --out-suffix _latency_sample
```
