"""
run_all.py - run the LLM internals lessons and check their OUTCOMES.

Same harness as ml_course/run_all.py: every lesson prints `[tag] key=value`
lines (common.kv), parsed into {tag: {key: value}}; each check is a predicate
on the EFFECT a lesson teaches, not on exact numbers. A missing tag (lesson
crashed early) fails the check.

Run in WSL, env `ft`:
    python llm_internals_course/run_all.py                  # all lessons, --quick
    python llm_internals_course/run_all.py 16 17            # selected lessons
    python llm_internals_course/run_all.py --full --save results_full.json
    python llm_internals_course/run_all.py --compare a.json b.json
Full output of each lesson: llm_internals_course/outputs/logs/<lesson>.log
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "outputs" / "logs"

R = dict[str, dict[str, object]]
Check = tuple[str, Callable[[R], bool]]

CHECKS: dict[str, list[Check]] = {
    "16": [("bert-base shape ~110M params", lambda r: 105 < r["bert-base"]["params_m"] < 115),
           ("our BERT == HF BertModel", lambda r: r["parity"]["max_diff_tokens"] < 1e-4 and r["parity"]["max_diff_pooled"] < 1e-4
            and r["parity"]["params_equal"] is True),
           ("bidirectional MLM fills both halves", lambda r: min(r["mlm-bidirectional"]["left"], r["mlm-bidirectional"]["right"]) > 0.9),
           ("causal mask can't use right context", lambda r: r["mlm-causal"]["left"] < 3 * r["chance"]["acc"]
            and r["mlm-causal"]["right"] > 0.9)],
    "17": [("cross-encoder sees a 2-segment pair", lambda r: r["inputs"]["cross_segments"] == 2),
           ("cross-encoder beats bi-encoder at recall@1", lambda r: r["quality-cross"]["r1"] > r["quality-bi"]["r1"]),
           ("rerank top-k recovers cross quality", lambda r: r["quality-bi-rerank"]["mrr"] >= r["quality-cross"]["mrr"] - 0.05),
           ("cross-encoder better on direction pairs", lambda r: r["directional"]["cross_correct"] > r["directional"]["bi_correct"]),
           ("cross cost grows with N, bi stays cheap", lambda r: r["cost-n1000"]["cross_ms"] > 3 * r["cost-n100"]["cross_ms"]
            and r["cost-n1000"]["ratio"] > 5)],
}

KV_LINE = re.compile(r"^\[([\w-]+)\] (.*)$", re.M)


def parse_value(s: str) -> object:
    if s in ("True", "False"):
        return s == "True"
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def parse(out: str) -> R:
    results: R = {}
    for tag, rest in KV_LINE.findall(out):
        results[tag] = {k: parse_value(v) for k, v in (p.split("=", 1) for p in rest.split() if "=" in p)}
    return results


def lessons(selected: list[str]) -> list[Path]:
    files = sorted(HERE.glob("[0-9][0-9]_*.py"))
    return [p for p in files if any(p.name.startswith(s + "_") for s in selected)] if selected else files


def run_lesson(path: Path, quick: bool, timeout: int) -> dict:
    key = path.name.split("_")[0]
    t0 = time.perf_counter()
    cmd = [sys.executable, str(path)] + (["--quick"] if quick else [])
    try:
        proc = subprocess.run(cmd, check=False, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=timeout, stdin=subprocess.DEVNULL, cwd=HERE)
        out, code = proc.stdout + "\n" + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        out, code = ((e.stdout or "") if isinstance(e.stdout, str) else "") + "\nTIMEOUT", -1
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f"{path.stem}.log").write_text(out, encoding="utf-8")
    parsed = parse(out)
    checks = {}
    for desc, pred in CHECKS.get(key, []):
        try:
            checks[desc] = bool(pred(parsed))
        except (KeyError, TypeError):   # tag missing (crash) or wrong type (e.g. 'diverged' vs float)
            checks[desc] = False
    return {"lesson": path.stem, "exit": code, "seconds": round(time.perf_counter() - t0, 1), "checks": checks,
            "results": parsed, "tail": out[-800:] if code else ""}


def print_table(runs: list[dict]) -> None:
    print(f"\n{'lesson':<36} {'exit':>5} {'checks':>7} {'seconds':>8}")
    tp = tt = 0
    for r in runs:
        p, t = sum(r["checks"].values()), len(r["checks"])
        tp, tt = tp + p, tt + t
        print(f"{r['lesson']:<36} {r['exit']:>5} {p:>3}/{t:<3} {r['seconds']:>8.0f}")
    print(f"{'TOTAL':<36} {'':>5} {tp:>3}/{tt:<3} {sum(r['seconds'] for r in runs):>8.0f}")


def compare(a_path: str, b_path: str) -> None:
    a, b = (json.loads(Path(p).read_text()) for p in (a_path, b_path))
    bl = {r["lesson"]: r for r in b["runs"]}
    for r in a["runs"]:
        o = bl.get(r["lesson"])
        cell = lambda x: f"{sum(x['checks'].values())}/{len(x['checks'])} {x['seconds']:5.0f}s" if x else "-"  # noqa: E731
        print(f"{r['lesson']:<36} {cell(r):>14} {cell(o):>14}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lessons", nargs="*", help="lesson prefixes, e.g. 09 11 (default: all)")
    ap.add_argument("--full", action="store_true", help="full-length runs instead of --quick")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--save", help="write results JSON here")
    ap.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"))
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return

    runs = []
    for path in lessons(args.lessons):
        r = run_lesson(path, quick=not args.full, timeout=args.timeout)
        failed = [k for k, v in r["checks"].items() if not v]
        print(f"{r['lesson']:<36} exit={r['exit']} {r['seconds']:>6.0f}s  failed={failed or '-'}", flush=True)
        if r["exit"]:
            print("  " + r["tail"].replace("\n", "\n  "))
        runs.append(r)
    print_table(runs)
    if args.save:
        Path(args.save).write_text(json.dumps({"mode": "full" if args.full else "quick", "runs": runs}, indent=2))
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
