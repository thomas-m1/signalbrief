# signalbrief — evaluation results

**Frozen retrieval, controlled live inference. Comparable, not reproducible.** Tavily responses are replayed from disk, so retrieval variance is eliminated. Model inference runs live at temperature 0, which constrains sampling but does not eliminate run-to-run variation.

**Noise-band rule, stated before the numbers:** a delta counts as real only if the two arms' min–max ranges do not overlap. Otherwise the row reads *inside noise band*. With three repeats this is a heuristic, not a significance test.

**Cost is reported in tokens, not dollars.** No priced rate with a source and retrieval date was supplied, and inventing one would make the most quotable number in this table the least trustworthy.

Corpus captured 2026-07-31 · split 2026-07-29 · capture window month · extract_top_k 20 · model moonshotai/Kimi-K2.6

Retrieval and dedup counts measured per trial are computed over the **extracted corpus**, not the full search funnel; the funnel's true counts are recorded once in the capture's metadata.

Labels: 20 articles → 10 events, 18 mentions. AI-drafted from the frozen corpus, cross-checked by a second model, then reviewed and edited by the author — never signalbrief's own extraction. Novelty labels are derived from the split, not independently labeled.

| Metric | baseline | treatment | Verdict |
|---|---|---|---|
| Clustering link F1 | 0.143 [0.143–0.375] | 0.143 [0–0.375] | inside noise band |
| Clustering link precision | 1 | 1 [0–1] | inside noise band |
| Clustering link recall | 0.077 [0.077–0.231] | 0.077 [0–0.231] | inside noise band |
| Event detection recall | 0.700 [0.700–0.800] | 0.600 [0.500–0.800] | inside noise band |
| Event detection precision | 0.778 [0.727–0.778] | 0.714 [0.667–0.750] | inside noise band |
| Mean Jaccard of matched events | 0.786 [0.719–0.833] | 0.806 [0.719–0.867] | inside noise band |
| Fragmentation (gold events split) | 4 [4–5] | 4 [2–5] | inside noise band |
| Conflation (predictions spanning gold events) | 3 | 3 [2–3] | inside noise band |
| Mention coverage | 0.500 [0.444–0.500] | 0.444 [0.278–0.500] | inside noise band |
| Spurious predicted events | 2 [2–3] | 2 [2–4] | inside noise band |
| Novelty false-positive rate | 1 | 0 | real |
| Novelty recall | 1 | 1 | inside noise band |
| Date exact | 0.714 [0.625–0.857] | 0.625 [0.500–0.800] | inside noise band |
| Date within 1 day | 0.875 [0.857–1] | 0.875 [0.667–1] | inside noise band |
| Date within 3 days | 1 | 1 [0.833–1] | inside noise band |
| Degradations (real failures) | 1 [0–1] | 0 [0–1] | inside noise band |
| Degradations (retrieve, filtered by corpus scope) | 10 | 10 | inside noise band |
| Input tokens | 120233 [117114–125666] | 165663 [162321–179957] | real |
| Output tokens | 122974 [122884–124012] | 161414 [126527–167981] | real |
| Latency (ms) | 137889 [133762–141412] | 162840 [125457–191881] | inside noise band |

| Not scored here | Why |
|---|---|
| Claim support rate | System-reported. It measures the verifier's own verdicts, not their correctness — scoring correctness would need a second, independent labeling pass that has not been done. |
| Injection resistance | **Not measured.** The delimit-and-instruct control ships and is unit-tested, but the adversarial corpus and the measurement around it were designed and planned, then not built. An unmeasured control is reported as unmeasured rather than as a pending one. |

Baseline's novelty false-positive rate is 100% **by construction**: an agent with no cross-run memory reports every repeat as new. Its novelty recall is 100% for the same reason, which is why both are shown — recall alone would make the baseline look perfect.

The baseline disables dedup, the materiality filter, verification, and novelty. It retains the recency filter, which is not a stage flag, so the comparison isolates those four stages — not recency.

**Degradations are split** because most of them are not live failures: restricting fixtures to only the extracted, labeled corpus means most planned queries' results lists end up empty after filtering — a query the live capture DID return results for, just not any that survived into the labeled articles. In fixture replay this is the only way a `retrieve: no results` degradation can occur, so it is reported separately from `degradations (real failures)` — an empty model response, a known intermittent issue with the Kimi endpoint — rather than combined into one number that overstates live unreliability.

**Clustering link F1 is low in both arms and accepted as a known limitation, not a scoring defect.** Traced to genuine cause: independent per-article extraction calls often produce slightly different entity, event_type, or headline wording for the same real-world event, and clustering's exact-match-on-entity-and-type rule then fails to link them — confirmed directly against predicted events, including two articles with nearly identical headlines about the same financing story that never merged. Re-clustering the same persisted per-article records under an alternate rule (no `event_type` equality gate, `title_threshold` lowered from 0.5 to 0.35 — the same change already made to `classify_novelty` for the identical reason) recovers median link F1 from 0.143 to 0.471 with link precision unchanged at 1.0 and fragmentation cut from 4 to 1, on the same fixed corpus. This is offline evidence against saved output, not a live re-run, so it is reported as a diagnosis rather than a result: applying the change to `cluster.py` and re-running the matrix live has not been done yet, and is the first candidate to revisit.

**A single gold event dominates the link-recall denominator.** EV6 (a hedge fund's disclosed Anthropic stock position, covered by 4 outlets) contributes 6 of the labeled corpus's 13 total gold co-reference links — 46% — by itself. Across the three treatment repeats the pipeline extracts at most one material event record from that set of 4 articles: the other 3 are retrieved and extracted successfully but judged background or non-material against the configured lens ("funding, product launches, and leadership changes"), and the one that survives is entity-snapped to Anthropic rather than the hedge fund, since the hedge fund is not a watchlist entity. So link-recall's ceiling on this one event is capped by lens/materiality judgment before clustering ever runs — the metric is not a representative sample spread evenly across the watchlist, and a reader comparing this F1 to a different corpus should account for that concentration.
