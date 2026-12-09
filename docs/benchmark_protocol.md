# Reproducible evaluation protocol

## Evidence status
The repository contains 40 knowledge records, 31 bulletin records, 105 weekly CSV records (excluding header and units row), 90 retrieval queries and 90 end-to-end tasks. Training script generates 180 train and 40 validation images. No original logged results for the reported 93.3% Recall@1, 0.954 MRR, +8pt hard subset, mAP50 0.819, or 90/90 DeepSeek score were available in the base revision. Treat these as unverified until the corresponding artifacts are exported. Do not mix old and new scores.

## Reproduce
Use a fixed commit, model identifier, embedding provider, hardware, temperature, top_k, task IDs and worker count. Record timestamps, run configuration and dataset hashes. Use one provider per process.

```bash
python eval/retrieval_eval.py --modes bm25 --top-k 5
python eval/retrieval_eval.py --modes vector,bm25,hybrid --top-k 5
python eval/run_eval.py --suite all --workers 1 --tag multi
python eval/run_eval.py --suite all --workers 1 --tag single --architecture single
python eval/run_eval.py --suite all --workers 1 --tag no_audit --no-audit
python eval/run_eval.py --suite all --workers 1 --tag no_return --no-return
python eval/compare.py multi single no_audit no_return
```

For provider comparison set LLM_PROVIDER and LLM_MODEL explicitly for each run; use identical task IDs and other config. Use real APIs only with authorization, and report actual prompt/completion tokens; costs require provider-specific effective prices, including caching and thinking charges. Mock tokens are synthetic. Do not compare mock performance with real API runs. Single and multi use the same evidence inputs, tools, corpus and judge; their call budgets differ by design, so report cost/quality trade-offs. No-audit and no-return are distinct ablations.

## Reporting

Report legacy rule-based pass rate separately from run-scoped citation provenance and strict pass rate. The legacy judge uses keyword coverage and citation registry checks, not semantic correctness. Strict pass adds run-scoped provenance and excludes failed/insufficient audits. Neither certifies entailment. For semantic validation, manually label claims against the actual cited evidence, blind to run variant, and report unsupported-claim rate with sample size; do not claim a semantic accuracy figure from lexical overlap.

Save sanitized per-task results, summaries, trace samples (public sample inputs only), provider/model, commit SHA, dataset hashes, and retrieval per-query outputs. Exclude credentials, user uploads, and private prompts. Report failed tasks rather than filtering them. Publish reviewed artifacts under docs/benchmarks/ with the exact invocation and limitations.
