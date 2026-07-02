"""
Full-tree (tabular) Counterfactual Regret Minimization and its modern variants.

One class, `TabularCFR`, implements four algorithms selected by `variant`:

  'cfr'    -- vanilla CFR (Zinkevich et al. 2007), simultaneous updates.
  'cfr+'   -- CFR+ (Tammelin 2014): regret-matching+ (regrets floored at 0),
              alternating updates, and linear averaging of the strategy.
  'linear' -- Linear CFR (Brown & Sandholm 2019): iteration t's regret and
              strategy contributions are weighted by t.
  'dcfr'   -- Discounted CFR (Brown & Sandholm 2019): positive/negative regrets
              and the strategy sum are discounted on separate (alpha,beta,gamma)
              schedules. DCFR(1.5, 0, 2) is the paper's recommended default.

The recursion returns the 2-vector of expected utilities [u0, u1] at each node.
`average_strategy()` returns the profile that provably converges to a Nash
equilibrium (it is the *average* strategy, not the final one, that converges).
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np

from ..games.base import Game, State


def regret_matching(regret_sum: np.ndarray) -> np.ndarray:
    """Map a regret vector to a strategy: normalize the positive part, else uniform."""
    pos = np.maximum(regret_sum, 0.0)
    total = pos.sum()
    if total > 0:
        return pos / total
    return np.full(len(regret_sum), 1.0 / len(regret_sum))


class Node:
    __slots__ = ("actions", "regret_sum", "strategy_sum")

    def __init__(self, actions: List):
        self.actions = actions
        n = len(actions)
        self.regret_sum = np.zeros(n)
        self.strategy_sum = np.zeros(n)


class TabularCFR:
    def __init__(self, game: Game, variant: str = "cfr",
                 dcfr_params=(1.5, 0.0, 2.0)):
        self.game = game
        self.variant = variant.lower()
        assert self.variant in ("cfr", "cfr+", "linear", "dcfr")
        self.alpha, self.beta, self.gamma = dcfr_params
        self.nodes: Dict[str, Node] = {}
        self.iterations = 0
        # CFR+ and the discounted variants update one player per iteration.
        self.alternating = self.variant in ("cfr+", "linear", "dcfr")
        self.rm_plus = self.variant == "cfr+"   # floor cumulative regrets at 0

    def _node(self, key: str, actions: List) -> Node:
        node = self.nodes.get(key)
        if node is None:
            node = Node(actions)
            self.nodes[key] = node
        return node

    # ---- one full-tree traversal --------------------------------------------
    def _cfr(self, state: State, reach: np.ndarray, update_player) -> np.ndarray:
        if state.is_terminal():
            return np.asarray(state.returns(), dtype=float)

        if state.is_chance():
            value = np.zeros(2)
            for action, prob in state.chance_outcomes():
                r = reach.copy(); r[2] *= prob
                value += prob * self._cfr(state.apply(action), r, update_player)
            return value

        player = state.current_player()
        key = state.information_set_key()
        node = self._node(key, state.legal_actions())
        strategy = regret_matching(node.regret_sum)

        action_values = np.zeros((len(node.actions), 2))
        node_value = np.zeros(2)
        for i, action in enumerate(node.actions):
            r = reach.copy(); r[player] *= strategy[i]
            v = self._cfr(state.apply(action), r, update_player)
            action_values[i] = v
            node_value += strategy[i] * v

        # update regrets/strategy for the relevant player only
        if update_player is None or update_player == player:
            cf_reach = reach[1 - player] * reach[2]           # opponent x chance
            regrets = action_values[:, player] - node_value[player]
            self._accumulate(node, cf_reach * regrets, reach[player] * strategy)
        return node_value

    def _accumulate(self, node: Node, regret_delta: np.ndarray, strat_delta: np.ndarray):
        t = self.iterations
        if self.variant == "linear":
            node.regret_sum += t * regret_delta
            node.strategy_sum += t * strat_delta
        elif self.variant == "dcfr":
            pos = node.regret_sum > 0
            ta = (t ** self.alpha) / (t ** self.alpha + 1) if t > 0 else 0.0
            tb = (t ** self.beta) / (t ** self.beta + 1) if t > 0 else 0.0
            node.regret_sum[pos] *= ta
            node.regret_sum[~pos] *= tb
            node.regret_sum += regret_delta
            node.strategy_sum *= ((t / (t + 1)) ** self.gamma) if t > 0 else 0.0
            node.strategy_sum += strat_delta
        else:  # 'cfr' and 'cfr+'
            node.regret_sum += regret_delta
            if self.rm_plus:
                np.maximum(node.regret_sum, 0.0, out=node.regret_sum)
            # CFR+ uses linear (iteration-weighted) averaging
            weight = t if self.rm_plus else 1.0
            node.strategy_sum += weight * strat_delta

    # ---- public API ----------------------------------------------------------
    def iterate(self, n: int = 1):
        for _ in range(n):
            self.iterations += 1
            root = self.game.new_initial_state()
            if self.alternating:
                for p in (0, 1):
                    self._cfr(root, np.ones(3), update_player=p)
            else:
                self._cfr(root, np.ones(3), update_player=None)

    def average_strategy(self) -> Dict[str, np.ndarray]:
        avg = {}
        for key, node in self.nodes.items():
            s = node.strategy_sum
            total = s.sum()
            avg[key] = s / total if total > 0 else np.full(len(s), 1.0 / len(s))
        return avg

    def current_strategy(self) -> Dict[str, np.ndarray]:
        return {key: regret_matching(node.regret_sum) for key, node in self.nodes.items()}
