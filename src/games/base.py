"""
Extensive-form game interface.

This is a lightweight, OpenSpiel-style interface for *small* two-player
zero-sum imperfect-information games. Every solver (CFR, CFR+, MCCFR) and
evaluator (best-response / exploitability) in this project is written against
this interface only, so a new game (Kuhn, Leduc, ...) is plugged in simply by
implementing `State`.

Key concepts
------------
* A `State` is a node in the game tree (a *history* h in game-theory terms).
* A state is exactly one of: terminal, a chance node, or a decision node owned
  by one player.
* `information_set_key()` returns the string that *the acting player* uses to
  identify everything it knows. Two histories that the acting player cannot
  distinguish MUST return the same key -- that is the definition of an
  information set, and it is what makes the game imperfect-information.

Player convention: players are 0 and 1. `returns()` gives utilities for both
players at a terminal node; the games here are zero-sum so returns sum to 0.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple, Hashable

CHANCE = -1  # sentinel "player" id for chance nodes


class State(ABC):
    """A node in the extensive-form game tree."""

    @abstractmethod
    def is_terminal(self) -> bool:
        ...

    @abstractmethod
    def current_player(self) -> int:
        """Return 0 or 1 for a decision node, CHANCE for a chance node.

        Undefined at terminal nodes.
        """
        ...

    def is_chance(self) -> bool:
        return (not self.is_terminal()) and self.current_player() == CHANCE

    @abstractmethod
    def legal_actions(self) -> List[Hashable]:
        """Actions available at a decision node (not a chance node)."""
        ...

    @abstractmethod
    def chance_outcomes(self) -> List[Tuple[Hashable, float]]:
        """List of (action, probability) pairs at a chance node. Probs sum to 1."""
        ...

    @abstractmethod
    def apply(self, action: Hashable) -> "State":
        """Return the *new* state after taking `action`. States are immutable."""
        ...

    @abstractmethod
    def returns(self) -> List[float]:
        """Utility for [player0, player1] at a terminal node (zero-sum)."""
        ...

    @abstractmethod
    def information_set_key(self) -> str:
        """A string identifying the acting player's information set."""
        ...


class Game(ABC):
    """Factory + static metadata for a game."""

    num_players: int = 2

    @abstractmethod
    def new_initial_state(self) -> State:
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    # ---- tree utilities shared by every game ---------------------------------

    def information_sets(self) -> dict:
        """Enumerate every information set in the game by full tree walk.

        Returns a dict: info_set_key -> {"player": p, "actions": [...]}.
        Used for sanity checks (e.g. Leduc has 288 of them) and for building
        the full strategy profile in the tabular solvers.
        """
        infosets: dict = {}

        def walk(state: State):
            if state.is_terminal():
                return
            if state.is_chance():
                for action, _ in state.chance_outcomes():
                    walk(state.apply(action))
                return
            key = state.information_set_key()
            actions = state.legal_actions()
            if key not in infosets:
                infosets[key] = {"player": state.current_player(), "actions": list(actions)}
            for action in actions:
                walk(state.apply(action))

        walk(self.new_initial_state())
        return infosets

    def count_histories(self) -> dict:
        """Count terminal / chance / decision nodes -- a quick size report."""
        counts = {"terminal": 0, "chance": 0, "decision": 0}

        def walk(state: State):
            if state.is_terminal():
                counts["terminal"] += 1
                return
            if state.is_chance():
                counts["chance"] += 1
                for action, _ in state.chance_outcomes():
                    walk(state.apply(action))
                return
            counts["decision"] += 1
            for action in state.legal_actions():
                walk(state.apply(action))

        walk(self.new_initial_state())
        return counts
