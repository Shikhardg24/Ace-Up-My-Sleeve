"""
Fast CFR engine that runs over a `CompiledTree` (flat arrays) instead of
re-allocating `State` objects each iteration. `TabularCFR` remains the readable reference, and
the two are checked to produce identical exploitability on Kuhn.

Supported variants (the `variant` constructor argument):
  'cfr'    -- vanilla CFR (regret matching, simultaneous-style via alternating
              traversals, uniform strategy averaging)
  'cfr+'   -- CFR+ : regret-matching+ (regrets floored at 0 every update),
              alternating updates, linear strategy averaging (weight = t)
  'linear' -- Linear CFR : both regret and strategy increments weighted by t
  'dcfr'   -- Discounted CFR : positive regrets discounted by t^a/(t^a+1),
              negative by t^b/(t^b+1), strategy sum by (t/(t+1))^c

All variants use *alternating* updates (one player's regrets updated per
traversal); this is standard for CFR+ and works well for the others too.

The recursion returns the expected utility to **player 0**. Player 1's utility
is the negation (zero-sum), handled with a sign flip when accumulating regret.
"""
from __future__ import annotations

from typing import List
import numpy as np

from .tree import CompiledTree, TERMINAL, CHANCE, DECISION


def regret_matching(regret: np.ndarray) -> np.ndarray:
    """Turn a regret vector into a strategy: normalise the positive part,
    falling back to uniform when no action has positive regret."""
    pos = np.maximum(regret, 0.0)
    s = pos.sum()
    if s > 0.0:
        return pos / s
    return np.full(len(regret), 1.0 / len(regret))


class CompiledCFR:
    def __init__(self, game, variant: str = "cfr+",
                 dcfr_alpha: float = 1.5, dcfr_beta: float = 0.0,
                 dcfr_gamma: float = 2.0):
        self.tree = CompiledTree(game)
        self.variant = variant.lower()
        assert self.variant in ("cfr", "cfr+", "linear", "dcfr")
        self.alpha, self.beta, self.gamma = dcfr_alpha, dcfr_beta, dcfr_gamma

        n = self.tree.num_infosets
        self.regret_sum = [np.zeros(a) for a in self.tree.infoset_actions]
        self.strategy_sum = [np.zeros(a) for a in self.tree.infoset_actions]
        self.t = 0

        # local aliases for speed inside the hot recursion
        self._kind = self.tree.kind
        self._util0 = self.tree.util0
        self._children = self.tree.children
        self._probs = self.tree.probs
        self._player = self.tree.player
        self._infoset = self.tree.infoset

    # ------------------------------------------------------------------
    def _traverse(self, node: int, reach0: float, reach1: float,
                  reach_c: float, update_player: int) -> float:
        kind = self._kind[node]
        if kind == TERMINAL:
            return self._util0[node]
        if kind == CHANCE:
            v = 0.0
            probs = self._probs[node]
            for child, p in zip(self._children[node], probs):
                v += p * self._traverse(child, reach0, reach1, reach_c * p,
                                        update_player)
            return v

        # decision node
        player = self._player[node]
        iset = self._infoset[node]
        strategy = regret_matching(self.regret_sum[iset])
        children = self._children[node]
        util = np.empty(len(children))

        if player == 0:
            node_util = 0.0
            for a, child in enumerate(children):
                util[a] = self._traverse(child, reach0 * strategy[a], reach1,
                                         reach_c, update_player)
                node_util += strategy[a] * util[a]
        else:
            node_util = 0.0
            for a, child in enumerate(children):
                util[a] = self._traverse(child, reach0, reach1 * strategy[a],
                                         reach_c, update_player)
                node_util += strategy[a] * util[a]

        if player == update_player:
            # counterfactual reach = opponent reach * chance reach
            cf_reach = (reach1 if player == 0 else reach0) * reach_c
            my_reach = reach0 if player == 0 else reach1
            sign = 1.0 if player == 0 else -1.0  # convert util0 -> util_player

            inst = cf_reach * sign * (util - node_util)
            if self.variant == "linear":
                inst *= self.t
            self.regret_sum[iset] += inst
            if self.variant == "cfr+":
                np.maximum(self.regret_sum[iset], 0.0, out=self.regret_sum[iset])

            sw = self.t if self.variant in ("cfr+", "linear") else 1.0
            self.strategy_sum[iset] += sw * my_reach * strategy

        return node_util

    # ------------------------------------------------------------------
    def _discount(self):
        """DCFR per-iteration discounting of the accumulators."""
        if self.variant != "dcfr":
            return
        t = self.t
        pos_d = (t ** self.alpha) / (t ** self.alpha + 1.0)
        neg_d = (t ** self.beta) / (t ** self.beta + 1.0)
        str_d = (t / (t + 1.0)) ** self.gamma
        for r in self.regret_sum:
            r[r > 0] *= pos_d
            r[r < 0] *= neg_d
        for s in self.strategy_sum:
            s *= str_d

    def iterate(self, iters: int = 1):
        for _ in range(iters):
            self.t += 1
            # alternating updates: one traversal per player
            self._traverse(self.tree.root, 1.0, 1.0, 1.0, update_player=0)
            self._traverse(self.tree.root, 1.0, 1.0, 1.0, update_player=1)
            self._discount()

    # ------------------------------------------------------------------
    def average_strategy(self) -> dict:
        """Return {infoset_key: probability vector} from accumulated strategy."""
        out = {}
        for i in range(self.tree.num_infosets):
            s = self.strategy_sum[i]
            tot = s.sum()
            if tot > 0:
                out[self.tree.infoset_key[i]] = s / tot
            else:
                out[self.tree.infoset_key[i]] = np.full(len(s), 1.0 / len(s))
        return out

    def current_strategy(self) -> dict:
        out = {}
        for i in range(self.tree.num_infosets):
            out[self.tree.infoset_key[i]] = regret_matching(self.regret_sum[i])
        return out
