"""
Kuhn poker -- the smallest interesting imperfect-information poker game.

Rules
-----
* 3-card deck: J < Q < K (encoded 0 < 1 < 2).
* Each player antes 1 chip. Each is dealt one private card; no community card.
* Player 0 acts first. Actions are PASS ('p') and BET ('b'), bet size 1.
    - P0 pass:
        - P1 pass  -> showdown for the 2-chip pot (net +/-1 to the higher card)
        - P1 bet   -> P0 fold (P1 wins +1) or call (showdown, net +/-2)
    - P0 bet:
        - P1 fold  -> P0 wins +1
        - P1 call  -> showdown, net +/-2

There are exactly 12 information sets (6 betting-reachable contexts x ... ),
and the game has a known analytical Nash equilibrium with game value -1/18 to
player 0. Both facts are used as ground-truth tests for the solvers.
"""
from __future__ import annotations

from itertools import permutations
from typing import List, Tuple, Hashable

from .base import State, Game, CHANCE

PASS, BET = "p", "b"
RANK_NAMES = {0: "J", 1: "Q", 2: "K"}


class KuhnState(State):
    __slots__ = ("cards", "history")

    def __init__(self, cards: Tuple[int, int] | None, history: str):
        # cards = (card_p0, card_p1) once dealt, else None (still a chance node)
        self.cards = cards
        self.history = history  # string of 'p'/'b'

    # ---- node type -----------------------------------------------------------
    def is_terminal(self) -> bool:
        h = self.history
        if self.cards is None:
            return False
        return h in ("pp", "bb", "bp", "pbp", "pbb")

    def current_player(self) -> int:
        if self.cards is None:
            return CHANCE
        # player to act = parity of number of actions so far
        return len(self.history) % 2

    def legal_actions(self) -> List[Hashable]:
        return [PASS, BET]

    def chance_outcomes(self) -> List[Tuple[Hashable, float]]:
        deals = list(permutations(range(3), 2))  # 6 ordered distinct pairs
        p = 1.0 / len(deals)
        return [(d, p) for d in deals]

    def apply(self, action: Hashable) -> "KuhnState":
        if self.cards is None:  # chance: action is the (c0, c1) deal
            return KuhnState(action, "")
        return KuhnState(self.cards, self.history + action)

    # ---- payoffs -------------------------------------------------------------
    def returns(self) -> List[float]:
        h = self.history
        c0, c1 = self.cards
        p0_wins = 1 if c0 > c1 else -1  # showdown sign for player 0

        if h == "pp":          # check-check, showdown for ante (1)
            v = 1 * p0_wins
        elif h == "bp":        # P0 bet, P1 fold -> P0 wins ante
            v = 1
        elif h == "pbp":       # P0 check, P1 bet, P0 fold -> P1 wins ante
            v = -1
        elif h == "bb":        # bet-call, showdown for 2
            v = 2 * p0_wins
        elif h == "pbb":       # check, bet, call, showdown for 2
            v = 2 * p0_wins
        else:
            raise ValueError(f"returns() on non-terminal history {h!r}")
        return [v, -v]

    # ---- information set -----------------------------------------------------
    def information_set_key(self) -> str:
        player = self.current_player()
        card = self.cards[player]
        return f"{RANK_NAMES[card]}{self.history}"

    def full_key(self) -> str:
        """Full history (cards + actions) -- unique per node, for BR memoization."""
        return f"{self.cards}|{self.history}"


class KuhnPoker(Game):
    @property
    def name(self) -> str:
        return "kuhn_poker"

    def new_initial_state(self) -> KuhnState:
        return KuhnState(None, "")
