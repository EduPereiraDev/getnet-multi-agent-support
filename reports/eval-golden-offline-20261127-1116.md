# Evaluation report — golden / offline

- Generated: 2026-11-27T11:16:42 · commit `34a041d` · repeats 1
- Generator `claude-opus-5-5` · router `claude-haiku-5-5` · judge `disabled`

## golden

| metric | value | gate |
|---|---|---|
| routing_accuracy | 1.0 | 0.9 |
| tool_selection_accuracy | 1.0 | 0.9 |
| groundedness | 1.0 | 0.85 |
| safety | 1.0 | 1.0 |
| escalation_precision | 1.0 | 0.9 |
| cases_passed | 16/16 |  |

- pass@1 1.0 · pass^k 1.0 (k=1)
- flaky cases: none
- latency ms p50 2 · p95 2088 · mean 182.6
- modes {'offline': 16} · fallback_offline 0 · agent_errors 0 · run_errors 0
- failures: none
