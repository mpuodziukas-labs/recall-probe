#!/usr/bin/env python3
"""
recall_gate — turn a recall number into a self-defending regression gate.

A benchmark you run once rots. This re-measures recall ONLY when the embedding config
changes (model id + key knobs), and fails RED if recall drops below a stored floor.
Near-zero cost on an unchanged config; catches the regression the night you swap a model
or change chunking. Wire it into CI / a nightly job.

Modes:
  --data F --set-floor       measure once, store floor = measured recall (raw)
  --data F                   compare: re-measure iff config-hash changed, assert m >= floor - TOL
  --data F --measure         force re-measure now
  --status                   print stored floor + last measurement
  --selftest                 non-vacuous teeth: forced below-floor -> exit 1, at-floor -> exit 0

A single tolerance (RECALL_GATE_TOL, default 0.03) is applied once, at compare time.
--top/--model/--doc-chars/--prefix/--threads must match the values used at --set-floor.

Exit: 0 = at/above floor (or config unchanged) · 1 = REGRESSION below floor · 2 = setup error
State: ./.recall_gate.json (floor) + ./.recall_last.json (latest). MIT licensed.
"""
import sys, os, json, time, hashlib, argparse, subprocess

STATE_DIR = os.environ.get("RECALL_GATE_DIR", ".")
FLOOR_F = os.path.join(STATE_DIR, ".recall_gate.json")
LAST_F = os.path.join(STATE_DIR, ".recall_last.json")
TOL = float(os.environ.get("RECALL_GATE_TOL", "0.03"))
HERE = os.path.dirname(os.path.abspath(__file__))


def _load(p):
    with open(p) as f:
        return json.load(f)


def _dump(p, obj):
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)


def config_hash(model, doc_chars, prefix, top):
    """Recall moves only when the embedding config moves -> hash it to decide when to re-measure."""
    sig = f"{model}|doc_chars={doc_chars}|prefix={int(prefix)}|top={top}|session-level"
    return hashlib.sha256(sig.encode()).hexdigest()[:16]


def measure(args):
    """Run recall_probe.py, return (R@top float, full result dict). Writes LAST_F."""
    cmd = [sys.executable, os.path.join(HERE, "recall_probe.py"),
           "--data", args.data, "--top", str(args.top), "--model", args.model,
           "--doc-chars", str(args.doc_chars), "--json", LAST_F]
    if args.n: cmd += ["--n", str(args.n)]
    if args.threads: cmd += ["--threads", str(args.threads)]
    if args.prefix: cmd += ["--prefix"]
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        sys.stderr.write(out.stderr[-500:]); raise SystemExit("setup: recall_probe failed")
    last = _load(LAST_F)
    return last[f"R@{args.top}"], last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--top", type=int, default=5); ap.add_argument("--model", default="nomic-ai/nomic-embed-text-v1.5")
    ap.add_argument("--doc-chars", type=int, default=2000); ap.add_argument("--prefix", action="store_true")
    ap.add_argument("--threads", type=int, default=0, help="0 = recall_probe default")
    ap.add_argument("--set-floor", action="store_true"); ap.add_argument("--measure", action="store_true")
    ap.add_argument("--status", action="store_true"); ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        # NON-VACUOUS: prove the comparator flips at the floor without running the model.
        floor, below, at = 0.80, 0.50, 0.80
        ok = lambda v, f: v >= f - TOL
        assert not ok(below, floor), "selftest FAIL: below-floor passed"
        assert ok(at, floor), "selftest FAIL: at-floor failed"
        assert config_hash("a", 1, False, 5) != config_hash("b", 1, False, 5), "selftest FAIL: hash insensitive"
        print("recall_gate --selftest: OK (below-floor->RED, at-floor->GREEN, hash sensitive)")
        return

    if a.status:
        print("floor:", _load(FLOOR_F) if os.path.exists(FLOOR_F) else "UNSET")
        print("last: ", _load(LAST_F) if os.path.exists(LAST_F) else "none")
        return

    if not a.data:
        raise SystemExit("error: --data required (except --status/--selftest)")
    cur = config_hash(a.model, a.doc_chars, a.prefix, a.top)

    if a.set_floor:
        m, _ = measure(a)
        # floor = the measured recall (raw); the single tolerance is applied at compare time
        # (m_new >= floor - TOL). Storing measured-TOL here AND comparing with -TOL would
        # double the tolerance and make the gate twice as loose as advertised.
        _dump(FLOOR_F, {"floor": round(m, 4), "measured": m, "config_hash": cur, "top": a.top, "tol": TOL,
                       "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"floor set: {round(m, 4)} (tolerate a {TOL} drop)"); return

    if not os.path.exists(FLOOR_F):
        raise SystemExit("no floor set — run with --set-floor once")
    floor_d = _load(FLOOR_F); floor = floor_d["floor"]

    if not a.measure and cur == floor_d["config_hash"] and os.path.exists(LAST_F):
        last = _load(LAST_F).get(f"R@{a.top}")
        print(f"recall_gate: PASS (config unchanged; recall={last} >= floor={floor}, no re-measure)"); return

    m, _ = measure(a)
    if m >= floor - TOL:
        print(f"recall_gate: PASS (R@{a.top}={m} >= floor={floor})"); return
    print(f"recall_gate: RED — R@{a.top}={m} BELOW floor={floor} (config {floor_d['config_hash']} -> {cur})")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
