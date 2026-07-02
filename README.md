# PokerBots — CFR Poker Solver

A from-scratch implementation of **Counterfactual Regret Minimization** for two-player zero-sum imperfect-information poker, with a best-response / exploitability oracle and a K-Means card-abstraction pipeline. 

## What's here

- **Solvers** (`src/solvers/`): vanilla **CFR**, **CFR+**, **Linear CFR**,
  **Discounted CFR (DCFR)**, and **Monte-Carlo CFR** (external- and
  outcome-sampling). A readable `TabularCFR` reference plus a fast
  compiled-tree `CompiledCFR` engine, cross-checked for agreement.
- **Games** (`src/games/`): **Kuhn poker** (12 info sets) and **Leduc Hold'em**
  (the full **288**-information-set tree).
- **Evaluation** (`src/eval/`): an **exact best-response oracle** and
  **exploitability** (NashConv), handling the imperfect-information aggregation
  subtlety correctly.
- **Abstraction** (`src/abstraction/`): Monte-Carlo **E[HS] / E[HS²]** equity
  features for all **169** Texas Hold'em starting hands, bucketed with
  **K-Means** — the entry point for scaling toward heads-up limit Hold'em.

## Headline results

| claim | result |
|-------|--------|
| Recover Kuhn's analytic game value −1/18 | −0.0556 (all variants) |
| Leduc exploitability < 0.01 chips/game   | 0.0054 (CFR+, 1500 iters) |
| Full Leduc tree                          | 288 info sets, verified |
| 169-hand K-Means abstraction             | clean weak→strong buckets |

## Reproduce

```bash
PYTHONPATH=. python scripts/run_benchmarks.py   # -> results/ plots + results.json
PYTHONPATH=. python -m pytest tests/ -q          # 15 tests
```

Dependencies: `numpy`, `scipy`, `scikit-learn`, `matplotlib`, and `treys`
(fast 7-card hand evaluator, used only by the abstraction demo).
