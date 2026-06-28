# Contributing

Thanks for your interest. This is a small, deliberately-focused tool: measure retrieval recall honestly and reproducibly.

## Ground rules

- **Honesty over flattery.** No claim in the README should outrun what the code does. If you find an overclaim, that's a bug — open an issue.
- **Determinism is a feature.** Any change that makes the same inputs produce a different score needs a very good reason and a clear note.
- **Keep dependencies tiny.** `fastembed` + `numpy` only. Adding a dependency needs justification.

## Dev loop

```bash
pip install .
python recall_gate.py --selftest                          # fast, no model download
python recall_probe.py --data examples/tiny.json --top 5  # full path (downloads the model once)
```

CI runs the same on Python 3.9 and 3.12 (`.github/workflows/ci.yml`).

## What's welcome

- Additional retrieval granularities (turn-level, chunk-level) — as **opt-in flags**, clearly labeled, never silently changing the default session-level number.
- Adapters for more benchmarks, kept honest about how each defines a "hit."
- More `--model` coverage notes (which models need task-prefixes, etc.).

## What's not

- Anything that inflates a number without a reproducible justification.
- Heavy frameworks or network dependencies in the core path.

Open an issue before a large change so we can agree on the shape.
