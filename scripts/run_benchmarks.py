"""
Run the full benchmark suite and emit plots + a JSON results file.

Produces, under results/:
  convergence_kuhn.png   -- exploitability vs iterations, all solvers, log-log
  convergence_leduc.png  -- exploitability vs iterations on Leduc
  abstraction_buckets.png-- the 169 pre-flop hands coloured by K-Means bucket
  results.json           -- all numbers, for the write-up and for tests

This is the script behind the numbers quoted in the comprehensive guide.
"""
from __future__ import annotations

import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.games.kuhn import KuhnPoker
from src.games.leduc import LeducPoker
from src.solvers.compiled import CompiledCFR
from src.solvers.mccfr import MCCFR
from src.eval.best_response import exploitability, expected_value
from src.abstraction.equity import compute_all_169
from src.abstraction.buckets import bucket_hands, bucket_table, inertia_curve

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def log_checkpoints(max_iter: int, n: int = 14):
    pts = np.unique(np.round(np.logspace(0, np.log10(max_iter), n)).astype(int))
    return [int(p) for p in pts]


def converge(game, make_solver, max_iter, use_current=False): 
    s = make_solver()
    xs, ys = [], []
    done = 0
    for c in log_checkpoints(max_iter):
        s.iterate(c - done)
        done = c
        strat = s.current_strategy() if use_current else s.average_strategy()
        xs.append(c)
        ys.append(exploitability(game, strat))
    return xs, ys, s


def main():
    results = {}

    # ----------------------------- Kuhn -----------------------------
    print("== Kuhn ==")
    K = KuhnPoker()
    kuhn_curves = {}
    for variant in ("cfr", "cfr+", "linear", "dcfr"):
        xs, ys, s = converge(K, lambda v=variant: CompiledCFR(K, variant=v), 5000)
        v0 = expected_value(K, s.average_strategy())[0]
        kuhn_curves[variant] = (xs, ys)
        print(f"  {variant:7s} final expl={ys[-1]:.5f}  v0={v0:+.5f}")
        results.setdefault("kuhn", {})[variant] = {
            "iters": xs, "expl": ys, "game_value_p0": float(v0)}
    # MCCFR external on Kuhn
    xs, ys, s = converge(K, lambda: MCCFR(K, sampler="external", plus=True, seed=1), 200000)
    kuhn_curves["mccfr-ext"] = (xs, ys)
    print(f"  mccfr   final expl={ys[-1]:.5f}")
    results["kuhn"]["mccfr_external"] = {"iters": xs, "expl": ys}
    results["kuhn"]["analytic_value_p0"] = -1.0 / 18.0

    # ----------------------------- Leduc ----------------------------
    print("== Leduc ==")
    L = LeducPoker()
    leduc_curves = {}
    # vanilla CFR -> average strategy converges
    xs, ys, s = converge(L, lambda: CompiledCFR(L, variant="cfr"), 800)
    leduc_curves["cfr (avg)"] = (xs, ys)
    print(f"  cfr  (avg)     final expl={ys[-1]:.5f}")
    results.setdefault("leduc", {})["cfr_avg"] = {"iters": xs, "expl": ys}
    # CFR+ -> current strategy converges faster
    xs, ys, s = converge(L, lambda: CompiledCFR(L, variant="cfr+"), 1500,
                         use_current=True)
    leduc_curves["cfr+ (current)"] = (xs, ys)
    print(f"  cfr+ (current) final expl={ys[-1]:.5f}")
    results["leduc"]["cfrplus_current"] = {"iters": xs, "expl": ys}
    results["leduc"]["target"] = 0.02

    # ------------------------ convergence plots ---------------------
    for name, curves, fname, title in [
        ("kuhn", kuhn_curves, "convergence_kuhn.png", "Kuhn poker"),
        ("leduc", leduc_curves, "convergence_leduc.png", "Leduc Hold'em"),
    ]:
        plt.figure(figsize=(7, 5))
        for label, (xs, ys) in curves.items():
            plt.loglog(xs, ys, marker="o", ms=3, label=label)
        if name == "leduc":
            plt.axhline(0.02, ls="--", c="gray", lw=1, label="0.02 target")
        plt.xlabel("iterations")
        plt.ylabel("exploitability (chips/game)")
        plt.title(f"CFR convergence — {title}")
        plt.legend(fontsize=8)
        plt.grid(True, which="both", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(RES, fname), dpi=120)
        plt.close()
        print(f"  wrote {fname}")

    # ------------------------- abstraction --------------------------
    print("== Abstraction (Hold'em pre-flop) ==")
    t0 = time.time()
    feats = compute_all_169(board_samples=120, opp_samples=45, seed=0)
    print(f"  computed 169-hand equities in {time.time()-t0:.1f}s")
    K_BUCKETS = 8
    labels, km, scaler, X = bucket_hands(feats, k=K_BUCKETS, seed=0)
    table = bucket_table(feats, labels)
    results["abstraction"] = {
        "n_hands": len(feats), "k": K_BUCKETS,
        "buckets": {str(b): hands for b, hands in table.items()},
        "features": {f.label: [round(f.e_hs, 4), round(f.e_hs2, 4)] for f in feats},
        "inertia_curve": inertia_curve(feats, [2, 4, 6, 8, 10, 12, 16, 20]),
    }
    for b, hands in table.items():
        print(f"  bucket {b}: {' '.join(hands[:10])}{' ...' if len(hands)>10 else ''}")

    # scatter plot coloured by bucket
    plt.figure(figsize=(7, 6))
    sc = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=40)
    for f in feats:
        if f.label in ("AA", "KK", "AKs", "72o", "22", "JTs", "AQo", "T9s"):
            plt.annotate(f.label, (f.e_hs, f.e_hs2), fontsize=7,
                         xytext=(3, 3), textcoords="offset points")
    plt.xlabel("E[HS]  (expected hand strength)")
    plt.ylabel("E[HS²]  (per-board equity, 2nd moment)")
    plt.title(f"K-Means card abstraction — 169 hands → {K_BUCKETS} buckets")
    plt.colorbar(sc, label="bucket (weak → strong)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RES, "abstraction_buckets.png"), dpi=120)
    plt.close()
    print("  wrote abstraction_buckets.png")

    # ----------------------------- save -----------------------------
    with open(os.path.join(RES, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("wrote results.json")


if __name__ == "__main__":
    main()
