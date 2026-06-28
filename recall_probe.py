#!/usr/bin/env python3
"""
recall_probe — measure the retrieval recall of a local memory / RAG system on the public
LongMemEval benchmark, fully offline. No API key, no cloud, nothing leaves the machine.

Most "AI memory" / RAG systems are never measured. This gives you a number: per question,
embed each candidate session + the question with the SAME embedding model your system uses,
rank by cosine in-memory, and check whether a gold answer-session lands in the top-k (recall@k).

Deterministic: same inputs + model => identical score. Model-agnostic via FastEmbed
(default: nomic-ai/nomic-embed-text-v1.5). Session-level recall.

Dataset: LongMemEval (Wu et al., ICLR 2025) — https://github.com/xiaowu0162/LongMemEval
Each record needs: question, haystack_sessions (list of [{role,content},...]),
haystack_session_ids (parallel), answer_session_ids (gold). A tiny synthetic example ships
in examples/ so you can run with zero download.

Usage:
  recall_probe.py --data longmemeval_s.json [--n N] [--top 5] [--model NAME]
                  [--doc-chars 2000] [--threads 4] [--prefix] [--json OUT]

  --prefix applies nomic asymmetric task-prefixes (search_query:/search_document:).
  --json writes the full result (baseline-comparable, reproducible).

MIT licensed. Public benchmark + public model + deterministic harness = the number replays.
"""
import sys, os, json, argparse, time
import multiprocessing as mp

# NOTE: we do NOT force HF_HUB_OFFLINE — FastEmbed downloads the model on first run, then
# uses its cache. Set HF_HUB_OFFLINE=1 yourself if you've pre-cached and want a hard offline run.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np

DEFAULT_MODEL = "nomic-ai/nomic-embed-text-v1.5"

_models = {}
def get_model(name, threads):
    """Cache one TextEmbedding per model id (keyed dict — no global-mutable name tracking)."""
    if name not in _models:
        from fastembed import TextEmbedding
        _models[name] = TextEmbedding(name, threads=threads)
    return _models[name]


def embed(texts, name, threads, prefix, doc_chars, batch_size=4):
    """L2-normalized float32 matrix. Small batch_size bounds ONNX attention memory on long docs."""
    model = get_model(name, threads)
    vecs = list(model.embed([prefix + t[:doc_chars] for t in texts], batch_size=batch_size))
    m = np.asarray(vecs, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


def session_text(session):
    return "\n".join(f"{t.get('role', '')}: {t.get('content', '')}" for t in session)


def main():
    ap = argparse.ArgumentParser(description="Measure local memory/RAG retrieval recall on LongMemEval.")
    ap.add_argument("--data", required=True, help="LongMemEval-format JSON (list of records)")
    ap.add_argument("--n", type=int, default=0, help="limit to first N records (0 = all)")
    ap.add_argument("--top", type=int, default=5, help="primary recall@k (default 5)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"FastEmbed model id (default {DEFAULT_MODEL})")
    ap.add_argument("--doc-chars", type=int, default=2000, help="truncate each session to N chars before embedding")
    ap.add_argument("--threads", type=int, default=max(2, mp.cpu_count() - 2))
    ap.add_argument("--prefix", action="store_true", help="apply nomic search_query:/search_document: task prefixes")
    ap.add_argument("--json", default="", help="write full result JSON to this path")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        sys.exit(f"error: --data file not found: {args.data}")
    with open(args.data) as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        sys.exit("error: --data must be a JSON list of LongMemEval records")
    # deterministic order: by question_id when present (stable no-op when absent)
    data.sort(key=lambda r: r.get("question_id", ""))
    if args.n > 0:
        data = data[: args.n]
    if not data:
        sys.exit("error: no records loaded")
    # validate schema up front with a clear message (better than a deep KeyError mid-run)
    REQUIRED = ("question", "haystack_sessions", "haystack_session_ids", "answer_session_ids")
    for i, r in enumerate(data):
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            sys.exit(f"error: record {i} (question_id={r.get('question_id','?')}) missing keys: {missing}")
        if len(r["haystack_sessions"]) != len(r["haystack_session_ids"]):
            sys.exit(f"error: record {i}: haystack_sessions ({len(r['haystack_sessions'])}) "
                     f"!= haystack_session_ids ({len(r['haystack_session_ids'])})")
    unanswerable = 0   # gold sessions absent from the haystack => unanswerable by retrieval (honest miss)

    dpfx = "search_document: " if args.prefix else ""
    qpfx = "search_query: " if args.prefix else ""
    K = args.top
    ks = sorted({1, 3, 5, 10, K})
    hits = {k: 0 for k in ks}
    by_type = {}
    t0 = time.time()

    for i, r in enumerate(data):
        sessions = r["haystack_sessions"]
        sids = r["haystack_session_ids"]
        gold = set(r["answer_session_ids"])
        if not (gold & set(sids)):
            unanswerable += 1   # no gold session in the haystack -> recall can't hit it (honest miss)
        dv = embed([session_text(s) for s in sessions], args.model, args.threads, dpfx, args.doc_chars)
        qv = embed([r["question"]], args.model, args.threads, qpfx, args.doc_chars)[0]
        # dv and qv are L2-normalized (see embed), so dv @ qv IS cosine similarity. Rank descending.
        order = np.argsort(-(dv @ qv))
        topk_ids = [sids[j] for j in order]
        qt = r.get("question_type", "unknown")
        b = by_type.setdefault(qt, {k: 0 for k in ks}); b["_n"] = b.get("_n", 0) + 1
        for k in ks:
            hit = 1 if (gold & set(topk_ids[:k])) else 0
            hits[k] += hit; b[k] += hit
        if (i + 1) % 25 == 0:
            print(f"  ..{i+1}/{len(data)}  running R@{K}={hits[K]/(i+1):.4f}", file=sys.stderr)

    n = len(data)
    result = {
        "benchmark": "LongMemEval",
        "model": args.model,
        "config": {"prefix": bool(args.prefix), "doc_chars": args.doc_chars, "top_k": K, "session_level": True},
        "n": n,
        **{f"R@{k}": round(hits[k] / n, 4) for k in ks},
        f"by_type_R@{K}": {t: round(v[K] / v["_n"], 4) for t, v in sorted(by_type.items())},
        "unanswerable": unanswerable,   # records whose gold session wasn't in the haystack (counted as misses)
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=2))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=2)
    print(f"R@{K}={hits[K] / n:.4f}")


if __name__ == "__main__":
    main()
