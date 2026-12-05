# VoiceGuard AI — Measured Benchmark & Evaluation Report

## 1. 100,000-Record Synthetic Benchmark (Bounded Streaming + SQLite WAL)

| Metric | Measured Value |
| :--- | :--- |
| Total Synthetic Records Streamed | 100,000 |
| Bounded Chunk Size | 1,000 |
| LLM Engine Status | `SKIPPED` |
| Total Wall-Clock Time | 342.622 s |
| End-to-End Throughput (Detect + Dedup + SQLite WAL Persist) | **291.87 calls/sec** |
| Avg Per-Call Detection Latency | 0.9858 ms |
| P50 Detection Latency | 0.8679 ms |
| P95 Detection Latency | 1.6551 ms |
| P99 Detection Latency | 2.3821 ms |
| Peak Python Heap Memory (`tracemalloc`) | 16.99 MB |
| SQLite Database Size | 258.21 MB |
| Unique Calls Inserted | 94,904 |
| Duplicates Skipped | 5,096 |
| Violations Persisted | 23,360 |
| Processing Failures | 0 |

### Verdict & Category Breakdown
- **Verdicts:** `{"FAIL": 23360, "PASS": 71544}`
- **Categories:** `{"ACCURACY_FABRICATION": 3295, "AUTHENTICATION": 3355, "FINANCIAL_SAFETY": 6708, "PRIVACY": 6694, "PROFESSIONAL_CONDUCT": 3308}`

## 2. Labeled Synthetic Evaluation Subset (`synthetic_labeled_eval_v1`)

> Measured strictly on the 250-sample labeled synthetic evaluation dataset (LLM disabled).

| Metric | Value |
| :--- | :--- |
| Labeled Samples | 250 |
| True Positives / True Negatives | 100 / 150 |
| False Positives / False Negatives | 0 / 0 |
| Precision | 1.0000 |
| Recall | 1.0000 |
| F1 Score | 1.0000 |
