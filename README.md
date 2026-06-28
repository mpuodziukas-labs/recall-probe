# recall-probe

**Measure your local memory / RAG retrieval recall on a public benchmark — offline, deterministic, zero egress.**

Most "AI memory" and RAG systems are never measured. They *feel* like they work. `recall-probe` gives you a number: how often does your retrieval actually surface the session that contains the answer?

It scores retrieval on **LongMemEval** (Wu et al., ICLR 2025) — a public long-term-memory benchmark — using the **same embedding model your system uses**, with cosine ranking done in-memory. No API key. The only network call is FastEmbed downloading the embedding model **once** on first run; after that (or if you pre-cache the model) it runs fully offline, and your *data* never leaves the machine. Same inputs + model → identical score, every time.

```bash
pip install fastembed numpy

# runs on the bundled synthetic example with zero download
python recall_probe.py --data examples/tiny.json --top 5
```

## Why

A benchmark number is only useful if it's **reproducible** and **honest**:

- **Reproducible** — public dataset + public model (default `nomic-ai/nomic-embed-text-v1.5` via [FastEmbed](https://pypi.org/project/fastembed/)) + a deterministic harness. The number replays; it isn't a screenshot.
- **Model-agnostic** — swap `--model` to any FastEmbed model and compare. Default runs CPU-only, offline, $0.
- **Honest about k** — reports R@1/R@3/R@5/R@10 and a per-question-type breakdown, so a gain at one cutoff that regresses at another can't hide.

## Run it for real

Download the LongMemEval dataset (see [LongMemEval](https://github.com/xiaowu0162/LongMemEval) — also mirrored on Hugging Face) and point `--data` at it:

```bash
python recall_probe.py --data longmemeval_s.json --n 50 --top 5 --json result.json
```

Each record needs: `question`, `haystack_sessions` (list of `[{role, content}, ...]`), `haystack_session_ids` (parallel), and `answer_session_ids` (the gold sessions). See `examples/tiny.json`.

Flags: `--n` (limit records), `--model` (FastEmbed id), `--doc-chars` (truncate sessions before embedding), `--threads`, `--prefix` (apply `search_query:`/`search_document:` task-prefixes — **correct only for Nomic models** that were trained with them; leave off for other models), `--json` (write full result).

## Don't let it rot — the regression gate

A recall number you measure once decays silently the day you swap a model or change chunking. `recall_gate.py` makes it self-defending: it hashes the embedding config and **re-measures only when that config changes**, failing red if recall drops below a stored floor. Near-zero cost on an unchanged config; wire it into CI or a nightly job.

```bash
python recall_gate.py --data longmemeval_s.json --n 50 --set-floor   # establish the floor once
python recall_gate.py --data longmemeval_s.json --n 50               # cheap check (PASS unless config changed)
python recall_gate.py --selftest                                     # non-vacuous teeth
```

Exit 0 = at/above floor (or config unchanged) · 1 = regression · 2 = setup error. Floor = the measured recall; a single configurable tolerance (`RECALL_GATE_TOL`, default 0.03) is applied at compare time, so the gate fails when recall drops more than the tolerance below where you set it.

Gate flags: `--measure` (force re-measure now), `--status` (print floor + last result). The retrieval knobs `--top` / `--model` / `--doc-chars` / `--prefix` / `--threads` must match the values you used at `--set-floor` (they're part of the config hash).

In CI (the bundled `.github/workflows/ci.yml` runs the selftest + example on Python 3.9 and 3.12):

```yaml
- run: python recall_gate.py --data longmemeval_s.json --n 50   # red on regression
```

## Notes

- **Session-level recall** (a hit = a gold answer-session in top-k). This is one honest, simple definition; turn-level or chunk-level retrieval will give different numbers — state which you used.
- Long sessions: `--doc-chars` caps text before embedding (attention is O(seq²); huge docs are slow). Different caps give different numbers — keep it fixed across a comparison.
- Determinism is **within a fixed environment** (same OS, NumPy/BLAS build, FastEmbed CPU ONNX path). Across different machines or BLAS backends, expect tiny float differences that rarely change ranking but can nudge a borderline number.

## License

MIT. PRs welcome.
