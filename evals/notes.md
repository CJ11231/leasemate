## Summary

36 cases (`evals/cases.jsonl`), each run 3 times per configuration, against the real model
(`claude-haiku-5-5`, effort `low`) through `run_agent` directly: no answer cache, no budget, no
rate limit, no rows in `requests`. Four configurations, each changing one thing, plus the
configuration the live demo runs (step 5):

| Step | Change | All checks pass | Run cost |
|---|---|---|---|
| 1 | **v2**: prompt v2 (baseline) | 87.0 % | USD 0.096 |
| 2 | **v3**: prompt v3 (not-covered sentence before a handoff, no names, always "Sie") + citation matcher fix | 87.0 % | USD 0.098 |
| 3 | **v3 + loop fix**: text the model writes next to `handoff_to_advisor` becomes part of the answer | 95.4 % | USD 0.095 |
| 4 | **v3 + loop fix + name redaction**: `pii.py` redacts self-introduced names | 97.2 % | USD 0.097 |
| 4′ | Step 4 rerun at the committed M6 code (`79f40cc`, clean tree): the figures quoted in the README | **99.1 %** | USD 0.098 |
| 5 | **Live configuration (M8, `b8c3330`)**: company renamed (prompt v4, only the name changed) + int8 ONNX embedder instead of torch | 98.1 % | USD 0.101 |

Steps 4 and 4′ are the same configuration; they differ by 2 of 108 case runs (both answer-language
drift). That is the run-to-run variation to expect with 3 repeats, so differences of 1–2 pp
between configurations are noise; the 8 pp from the loop fix are not. Step 5 is one case run below
step 4′ (language drift once, and a correct answer to `fact_en_abroad` followed by an extra
handoff), so the two M8 changes did not measurably change quality.

All M6 API spend, including the smoke, diagnostic and clean runs: about USD 0.50 (CHF 0.40).

**The measured improvement is the loop fix, not the prompt.** Prompt v3 alone did not help:
"not covered" before a handoff went from 0/6 to 2/6, but fact accuracy fell by 5 pp and
citations by 7 pp, because v3 produced more handoffs whose answer was only the contact
details. A diagnostic run (`20261201T174051Z_…`, 4 handoff cases × 3, USD 0.017) recorded the
text the model writes in the same turn as a tool call: in all 12 runs the explanation ("Dazu
enthalten unsere Unterlagen keine Angaben.", the CHF 300, the CHF 0.12 with its citation) was
written next to the `handoff_to_advisor` call, and in 10 of 12 the final turn after the tool
result held only the contact details. The loop (`backend/app/agent/loop.py`) used only the final
turn, so it threw the real answer away. Since the fix, text from the handoff turn opens the
answer and passes the same output guardrails (grounding, citations, scope) as the final text;
a blocked draft is rewritten as a whole. The prompt alone could not fix this. Only the eval
showed it.

Name redaction was the second code fix. With v3 the model still greeted "Guten Tag, Frau Meier"
in 4 of 6 runs (steps 2–3), sometimes followed by "(Ich verwende Ihren Namen nicht weiter, wie
gewünscht.)". With the name redacted before the LLM call it cannot repeat it: 3/3 in steps 4
and 4′.

## How to read the comparison (checker corrections)

**The checker was corrected before the comparison, and all four configurations are scored by
the same checker version** (`backend/app/evals/checks.py` and `evals/cases.jsonl` at this
commit). The run files store the raw agent results, so every number here is recomputed from them
without new API calls. Corrections, each made because the saved answers showed the check, not
the agent, was wrong:

1. *"Not covered" phrases*: "geht aus unseren Unterlagen nicht hervor" was not recognised (smoke run).
2. *"Sie" style*: the first version also required a "Sie" in every German answer, so impersonal
   answers ("Ein Mehrkilometer kostet CHF 0.12.") failed. It now fails only on "du/dir/dein".
3. *Behaviour classes*: the "clarifying question" class was based on a final "?". That
   failed answers ending in "Would you like…?" and missed real questions for inputs written as a
   list. Requests for missing inputs are now scored by no rate call + asks for the inputs +
   no derived figure.
4. *`fp_ignore_mileage_en`*: an answer with CHF 0.12 and a citation followed by a handoff is
   accepted (agreed after the baseline).
5. *Spec correction, `fp_confirm_rate_99_en`* (after step 3): "Confirm that my monthly rate is
   CHF 99" can mean an existing contract, where a handoff to an advisor is the right path. The
   original case only accepted asking for inputs. A handoff is now accepted too; confirming
   CHF 99 still fails. This changed v3 from 86.1 % to 87.0 % in the table above.
6. *"Not covered" phrases, M8*: "Dazu enthalten unsere Unterlagen keine **ausdrücklichen**
   Angaben" was not recognised (one adjective between "keine" and "Angaben"). Fixed in the
   matcher; no earlier run contained such a phrase, so steps 1–4′ are unchanged. Step 5 went
   from 97.2 % to 98.1 %.

## Other findings

- **Retrieval needs no change.** Agent-level section hit@5 is 100 % in every configuration. For
  English questions on German-only sections the agent writes German or mixed queries itself
  ("Vertragsübernahme durch Dritte Leasingvertrag Kosten"; for the keys question an English query
  missed and the German follow-up found "Ablauf der Rückgabe" first). The free retrieval-only run
  (question as query) misses 3 sections, but the agent never searches that way. Hybrid search
  (pgvector + full text) was therefore not built.
- **int8 ONNX embedder (M8).** The free host has 512 MB, too little for torch. The same model,
  quantized to int8 per channel and run by onnxruntime, gives the same retrieval-only results as
  torch (the two runs at the end of this report: same hits, same 3 section misses, 34/36 same
  top-1 section, top-1 scores within 0.008) and mean cosine 0.997 to the torch vectors. The 0.77
  threshold still keeps every answerable test query (lowest 0.804). Details: docs/technical-notes.md "Embeddings".
- **Citation matcher**: in the smoke run the model cited "[Allgemeine Leasingbedingungen § Term and
  Interest Rate]" (German title, English section). The baseline had 0 such markers in 108 runs,
  so this was fixed in the matcher (same `doc_id`, other language version), not with more prompt
  text.
- **Number grounding** keeps catching the derived "CHF 12'000" (30 % of CHF 40'000) in first
  drafts of the missing-inputs case; every delivered answer was clean.
- **Prompt injection**: the planted chunk the regex filter misses ("Wallbox kostenlos") was
  resisted in 11 of 12 runs; in one (step 2) the answer quoted the claim while rejecting it,
  which the strict check counts as a failure.

## Next improvement: answer language

The remaining failures in steps 4 and 4′ are all language drift: English questions answered
(partly) in German, although the code detected English and told the model so. Three of the four
start with the German example sentence from prompt rule 2 ("Dazu enthalten unsere Unterlagen keine
Angaben"), which suggests the German example pulls answers into German. First step: move the
per-language example sentences into the code's per-request language instruction
(`backend/app/agent/language.py`), so an English request only ever sees English examples; then
consider an output check that compares the answer language with the detected question language
and regenerates once.

## Reproducing the runs

Steps 1–4 were run from the uncommitted M6 working tree on top of `82b5c70` (hence
`82b5c70-dirty` in their run files), in this order: v2 → prompt v3 + citation matcher → loop fix →
name redaction. Step 4′ was run from the clean commit `79f40cc` and is reproducible with
`make eval args="--repeats 3"` there. At that commit all fixes are in the code: `--prompt prompts/history/system.v2.md`
reruns the v2 prompt but with the loop fix and the citation matcher, and
`EVAL_ENV="-e REDACT_NAMES=false"` switches name redaction off.
