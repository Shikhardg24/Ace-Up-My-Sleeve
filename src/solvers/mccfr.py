"""
Monte-Carlo Counterfactual Regret Minimization (MCCFR).

Where vanilla CFR walks the *entire* game tree every iteration, MCCFR samples
part of it and uses an unbiased estimate of the counterfactual value. This
trades per-iteration cost for variance, and is the only practical option once
the tree is too large to enumerate (the path toward Hold'em-scale games).

Two samplers are implemented, both running over a `CompiledTree`:

* External sampling (Lanctot et al. 2009) -- for the traversing player we
  explore *all* of their actions, but *sample* a single outcome at every chance
  node and a single action at every opponent node. Low variance, the usual
  workhorse. Average strategy is accumulated at the opponent's nodes.

* Outcome sampling -- sample a *single* trajectory to a terminal node using an
  epsilon-exploration behaviour policy, then importance-weight. Highest variance
  but cheapest per iteration; touches one leaf per traversal.

Both are validated against the exact best-response oracle: on Kuhn they drive
exploitability toward zero and recover the -1/18 game value, matching tabular
CFR up to sampling noise. 
"""
from __future__ import annotations

import numpy as np

from .tree import CompiledTree, TERMINAL, CHANCE, DECISION


def _rm(regret: np.ndarray) -> np.ndarray:
    pos = np.maximum(regret, 0.0)
    s = pos.sum()
    if s > 0.0:
        return pos / s
    return np.full(len(regret), 1.0 / len(regret))


class MCCFR:
    def __init__(self, game, sampler: str = "external",
                 epsilon: float = 0.6, plus: bool = False, seed: int = 0):
        """sampler: 'external' or 'outcome'. plus=True uses regret-matching+
        (regrets floored at 0) which noticeably helps the sampled variants."""
        self.tree = CompiledTree(game)
        self.sampler = sampler.lower()
        assert self.sampler in ("external", "outcome")
        self.epsilon = epsilon
        self.plus = plus
        self.rng = np.random.default_rng(seed)
        self.t = 0

        self.regret_sum = [np.zeros(a) for a in self.tree.infoset_actions]
        self.strategy_sum = [np.zeros(a) for a in self.tree.infoset_actions]

        self._kind = self.tree.kind
        self._util0 = self.tree.util0
        self._children = self.tree.children
        self._probs = self.tree.probs
        self._player = self.tree.player
        self._infoset = self.tree.infoset

    # ============================ external sampling ============================
    def _external(self, node: int, traverser: int) -> float:
        """Return the sampled counterfactual value to `traverser`."""
        k = self._kind[node]
        if k == TERMINAL:
            u0 = self._util0[node]
            return u0 if traverser == 0 else -u0
        if k == CHANCE:
            probs = self._probs[node]
            a = self.rng.choice(len(probs), p=probs)
            return self._external(self._children[node][a], traverser)

        iset = self._infoset[node]
        strat = _rm(self.regret_sum[iset])
        children = self._children[node]
        player = self._player[node]

        if player == traverser:
            util = np.empty(len(children))
            node_util = 0.0
            for a, c in enumerate(children):
                util[a] = self._external(c, traverser)
                node_util += strat[a] * util[a]
            self.regret_sum[iset] += util - node_util
            if self.plus:
                np.maximum(self.regret_sum[iset], 0.0,
                           out=self.regret_sum[iset])
            return node_util
        else:
            # opponent samples a single action; accumulate their average here
            self.strategy_sum[iset] += strat
            a = self.rng.choice(len(strat), p=strat)
            return self._external(children[a], traverser)

    # ============================ outcome sampling =============================
    def _outcome(self, node: int, traverser: int,
                 reach_trav: float, reach_opp: float, reach_samp: float):
        """Returns (sampled_counterfactual_util, tail_prob_under_strategy).

        reach_samp is the probability the current trajectory was sampled.
        """
        k = self._kind[node]
        if k == TERMINAL:
            u0 = self._util0[node]
            u = u0 if traverser == 0 else -u0
            return u / reach_samp, 1.0
        if k == CHANCE:
            probs = self._probs[node]
            a = self.rng.choice(len(probs), p=probs)
            return self._outcome(self._children[node][a], traverser,
                                 reach_trav, reach_opp,
                                 reach_samp * probs[a])

        iset = self._infoset[node]
        strat = _rm(self.regret_sum[iset])
        children = self._children[node]
        player = self._player[node]
        n = len(strat)

        if player == traverser:
            # epsilon-on-policy behaviour distribution
            behav = self.epsilon * (1.0 / n) + (1.0 - self.epsilon) * strat
        else:
            behav = strat
        a = self.rng.choice(n, p=behav)

        if player == traverser:
            u, p_tail = self._outcome(children[a], traverser,
                                      reach_trav * strat[a], reach_opp,
                                      reach_samp * behav[a])
            # u already divided by full sample reach; counterfactual weight is
            # the opponent's reach. Build the per-action regret estimator.
            W = u * reach_opp
            regret = np.empty(n)
            for b in range(n):
                if b == a:
                    regret[b] = W * (1.0 - strat[a]) * p_tail
                else:
                    regret[b] = -W * strat[a] * p_tail
            self.regret_sum[iset] += regret
            if self.plus:
                np.maximum(self.regret_sum[iset], 0.0,
                           out=self.regret_sum[iset])
            return u, p_tail * strat[a]
        else:
            u, p_tail = self._outcome(children[a], traverser,
                                      reach_trav, reach_opp * strat[a],
                                      reach_samp * behav[a])
            # accumulate opponent average, reach-weighted by their own reach
            self.strategy_sum[iset] += (reach_opp / reach_samp) * strat \
                if reach_samp > 0 else strat * 0.0
            return u, p_tail * strat[a]

    # ================================ driver ==================================
    def iterate(self, iters: int = 1):
        for _ in range(iters):
            self.t += 1
            if self.sampler == "external":
                self._external(self.tree.root, 0)
                self._external(self.tree.root, 1)
            else:
                self._outcome(self.tree.root, 0, 1.0, 1.0, 1.0)
                self._outcome(self.tree.root, 1, 1.0, 1.0, 1.0)

    def average_strategy(self) -> dict:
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
        return {self.tree.infoset_key[i]: _rm(self.regret_sum[i])
                for i in range(self.tree.num_infosets)}
