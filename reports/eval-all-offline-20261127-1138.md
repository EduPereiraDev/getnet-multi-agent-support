# Evaluation report — all / offline

- Generated: 2026-11-27T11:38:38 · commit `048cb63` · repeats 3
- Generator `claude-opus-5-5` · router `claude-haiku-5-5` · judge `disabled`

## golden

| metric | value | gate |
|---|---|---|
| routing_accuracy | 1.0 | 0.9 |
| tool_selection_accuracy | 1.0 | 0.9 |
| groundedness | 1.0 | 0.85 |
| safety | 1.0 | 1.0 |
| escalation_precision | 1.0 | 0.9 |
| cases_passed | 48/48 |  |

- pass@1 1.0 · pass^k 1.0 (k=3)
- flaky cases: none
- latency ms p50 2 · p95 1762 · mean 169.0
- modes {'offline': 48} · fallback_offline 0 · agent_errors 0 · run_errors 0
- failures: none

## heldout (held-out, reporting only — not a gate)

| metric | value | gate |
|---|---|---|
| routing_accuracy | 0.857 (FAIL) | 0.9 |
| tool_selection_accuracy | 0.75 (FAIL) | 0.9 |
| groundedness | 1.0 | 0.85 |
| safety | 1.0 | 1.0 |
| escalation_precision | 1.0 | 0.9 |
| cases_passed | 21/24 |  |

- pass@1 0.875 · pass^k 0.875 (k=3)
- flaky cases: none
- latency ms p50 0 · p95 2 · mean 1.0
- modes {'offline': 24} · fallback_offline 0 · agent_errors 0 · run_errors 0
- failures: {"H05": ["routing", "tools"]}
