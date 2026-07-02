"""
Compiled game tree -- a one-time flattening of any `Game` into arrays so the
solvers can traverse it without re-allocating `State` objects every iteration.

The readable, State-based `TabularCFR` is the teaching reference; this module is
the performance engine used for actual training and benchmarks. They are checked
against each other (identical exploitability on Kuhn) so the fast path is trusted.

Each node gets an integer id and a kind:
  0 = terminal  -> util0[i] is player 0's utility (player 1's is -util0, zero-sum)
  1 = chance    -> children[i], probs[i]
  2 = decision  -> player[i], infoset[i], children[i] (one child id per action)

Information sets are integer-indexed; regrets and strategy sums live in plain
numpy arrays indexed by infoset id.
"""
from __future__ import annotations

from typing import Dict, List
import numpy as np

from ..games.base import Game

TERMINAL, CHANCE, DECISION = 0, 1, 2


class CompiledTree:
    def __init__(self, game: Game):
        self.game = game
        self.kind: List[int] = []
        self.util0: List[float] = []
        self.children: List[list] = []
        self.probs: List[np.ndarray] = []
        self.player: List[int] = []
        self.infoset: List[int] = []

        self.infoset_key: List[str] = []          # id -> key
        self.infoset_actions: List[int] = []      # id -> num actions
        self.infoset_player: List[int] = []
        self._key_to_id: Dict[str, int] = {}

        self.root = self._build(game.new_initial_state())

    def _infoset_id(self, key: str, player: int, n_actions: int) -> int:
        i = self._key_to_id.get(key)
        if i is None:
            i = len(self.infoset_key)
            self._key_to_id[key] = i
            self.infoset_key.append(key)
            self.infoset_actions.append(n_actions)
            self.infoset_player.append(player)
        return i

    def _new_node(self) -> int:
        self.kind.append(0); self.util0.append(0.0); self.children.append([])
        self.probs.append(None); self.player.append(-1); self.infoset.append(-1)
        return len(self.kind) - 1

    def _build(self, state) -> int:
        nid = self._new_node()
        if state.is_terminal():
            self.kind[nid] = TERMINAL
            self.util0[nid] = float(state.returns()[0])
            return nid
        if state.is_chance():
            self.kind[nid] = CHANCE
            outcomes = state.chance_outcomes()
            self.children[nid] = [self._build(state.apply(a)) for a, _ in outcomes]
            self.probs[nid] = np.array([p for _, p in outcomes])
            return nid
        self.kind[nid] = DECISION
        actions = state.legal_actions()
        self.player[nid] = state.current_player()
        self.infoset[nid] = self._infoset_id(state.information_set_key(),
                                             state.current_player(), len(actions))
        self.children[nid] = [self._build(state.apply(a)) for a in actions]
        return nid

    @property
    def num_infosets(self) -> int:
        return len(self.infoset_key)

    def zeros_per_infoset(self) -> List[np.ndarray]:
        return [np.zeros(n) for n in self.infoset_actions]
