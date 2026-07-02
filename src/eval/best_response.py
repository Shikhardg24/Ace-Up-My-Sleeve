"""
Exact best response and exploitability -- the ground-truth quality metric.

Why this matters: CFR returns a strategy, but a strategy is only as good as how
hard it is to *exploit*. Exploitability measures exactly that. We compute an
EXACT best response (not an approximate one) by walking the full game tree, so
the number we report is a true upper bound on how many chips per game a perfect
adversary could win against our strategy.

Definitions (two-player zero-sum)
---------------------------------
* BestResponse(game, p, sigma).value()  =  the most player p can earn, in
  expectation, by playing optimally while the opponent is fixed at sigma.
* exploitability(sigma) = (v0 + v1) / 2, where v0 is player 0's best-response
  value vs sigma_1 and v1 is player 1's best-response value vs sigma_0. This is
  NashConv / 2. It is >= 0 always and == 0 exactly at a Nash equilibrium, where
  v0 = game value and v1 = -game value.

The exact best response must choose ONE action per information set (not per
history), so at each of p's info sets we aggregate the opponent+chance reach 
weights across every history in that info set before taking the argmax. That is
the crux that separates a correct imperfect-information BR from a naive
expectimax.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict
import numpy as np

from ..games.base import Game, State


class BestResponse:
    def __init__(self, game: Game, br_player: int, sigma: Dict[str, np.ndarray]):
        self.game = game
        self.p = br_player
        self.sigma = sigma
        self._val_memo: Dict[str, float] = {}
        self._best_action_memo: Dict[str, int] = {}
        # info set key -> list of (state, opp+chance reach) decision nodes
        self._infoset_nodes: Dict[str, list] = defaultdict(list)
        self._collect(game.new_initial_state(), 1.0)

    # ---- pass 1: gather the BR player's decision nodes with reach weights -----
    def _collect(self, state: State, reach: float):
        if state.is_terminal():
            return
        if state.is_chance():
            for action, prob in state.chance_outcomes():
                self._collect(state.apply(action), reach * prob)
            return
        if state.current_player() == self.p:
            self._infoset_nodes[state.information_set_key()].append((state, reach))
            for action in state.legal_actions():        # reach unchanged through BR node
                self._collect(state.apply(action), reach)
        else:
            probs = self.sigma[state.information_set_key()]
            for i, action in enumerate(state.legal_actions()):
                self._collect(state.apply(action), reach * probs[i])

    # ---- pass 2: memoized value of the subtree assuming p best-responds -------
    def _value(self, state: State) -> float:
        if state.is_terminal():
            return state.returns()[self.p]
        if state.is_chance():
            return sum(prob * self._value(state.apply(a)) for a, prob in state.chance_outcomes())

        key = state.full_key()
        cached = self._val_memo.get(key)
        if cached is not None:
            return cached

        if state.current_player() == self.p:
            a = self._best_action(state.information_set_key())
            v = self._value(state.apply(state.legal_actions()[a]))
        else:
            probs = self.sigma[state.information_set_key()]
            v = sum(probs[i] * self._value(state.apply(action))
                    for i, action in enumerate(state.legal_actions()))
        self._val_memo[key] = v
        return v

    def _best_action(self, infoset_key: str) -> int:
        cached = self._best_action_memo.get(infoset_key)
        if cached is not None:
            return cached
        nodes = self._infoset_nodes[infoset_key]
        actions = nodes[0][0].legal_actions()
        totals = np.zeros(len(actions))
        for state, reach in nodes:                      # aggregate across the info set
            for i, action in enumerate(actions):
                totals[i] += reach * self._value(state.apply(action))
        best = int(np.argmax(totals))
        self._best_action_memo[infoset_key] = best
        return best

    def value(self) -> float:
        return self._value(self.game.new_initial_state())


def expected_value(game: Game, sigma: Dict[str, np.ndarray]) -> np.ndarray:
    """On-policy value [u0, u1] when BOTH players follow sigma (no best response)."""
    def rec(state: State) -> np.ndarray:
        if state.is_terminal():
            return np.asarray(state.returns(), dtype=float)
        if state.is_chance():
            return sum(prob * rec(state.apply(a)) for a, prob in state.chance_outcomes())
        probs = sigma[state.information_set_key()]
        return sum(probs[i] * rec(state.apply(action))
                   for i, action in enumerate(state.legal_actions()))
    return rec(game.new_initial_state())


def exploitability(game: Game, sigma: Dict[str, np.ndarray]) -> float:
    """(v0 + v1) / 2 in chips per game. 0 at a Nash equilibrium."""
    v0 = BestResponse(game, 0, sigma).value()
    v1 = BestResponse(game, 1, sigma).value()
    return (v0 + v1) / 2.0
