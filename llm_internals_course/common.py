"""
common.py
---------
Shared helpers for the LLM internals course (same conventions as ml_course/).

Runs in the WSL conda env `ft` (torch, transformers). Lessons print result
lines in a fixed `[tag] key=value` form, which `run_all.py` regexes to check
OUTCOMES (e.g. "bidirectional MLM fills the left half, causal can't"), not
exact numbers.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

os.environ.setdefault("PYTHONHASHSEED", "0")


def parse_args(doc: str | None, extra: list[tuple[str, dict]] | None = None) -> argparse.Namespace:
    """--quick (fewer steps/repeats) and --seed for every lesson, plus lesson-specific flags."""
    ap = argparse.ArgumentParser(description=(doc or "").split("\n")[1] if doc else None)
    ap.add_argument("--quick", action="store_true", help="fewer steps / repeats (seconds per lesson)")
    ap.add_argument("--seed", type=int, default=0)
    for flag, kw in extra or []:
        ap.add_argument(flag, **kw)
    args = ap.parse_args()
    seed_all(args.seed)
    return args


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def section(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def fmt(v: object) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if (abs(v) < 1e-3 and v != 0) or abs(v) >= 1e4 else f"{v:.4f}"
    return str(v)


def kv(tag: str, **values: float | int | str | bool) -> None:
    """Print one machine-checkable result line: [tag] a=0.912 b=3."""
    print(f"[{tag}] " + " ".join(f"{k}={fmt(v)}" for k, v in values.items()), flush=True)


@contextmanager
def timed(label: str) -> Iterator[None]:
    t0 = time.perf_counter()
    yield
    print(f"  ({label}: {time.perf_counter() - t0:.1f}s)")


def table(rows: list[dict], cols: list[str] | None = None) -> None:
    """Print a list of dicts as an aligned table."""
    if not rows:
        return
    cols = cols or list(rows[0])
    w = {c: max(len(c), *(len(fmt(r.get(c, ""))) for r in rows)) for c in cols}
    print("  " + "  ".join(c.rjust(w[c]) for c in cols))
    for r in rows:
        print("  " + "  ".join(fmt(r.get(c, "")).rjust(w[c]) for c in cols))
