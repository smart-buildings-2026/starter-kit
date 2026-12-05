# Execution status

This folder records local/Kaggle execution state without committing generated
run artifacts. The following paths are intentionally ignored by Git:

- `runs/` for per-run logs and summaries;
- `results/` for evaluator output;
- `*.json` and `*.log` for generated status files.

Keep a short human-written note here only when it is useful for reproducing a
run. A recommended status record is:

```text
date: YYYY-MM-DD
policy: transfer
version: supervisory PID A2'
command: python -m smart_buildings.evaluate ...
score: ...
notes: ...
```
