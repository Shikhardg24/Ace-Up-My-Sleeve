"""
Leduc Hold'em -- the standard small benchmark for imperfect-information solvers.

Rules (the canonical formulation; Southey et al. 2005, "Bayes' Bluff")
----------------------------------------------------------------------
* Deck: 6 cards = ranks {J, Q, K} x 2 suits. Encoded as card index 0..5 with
  rank = index // 2, so {0,1}->J, {2,3}->Q, {4,5}->K. Suits never affect
  payoffs (they exist only so each rank can appear twice).
* Both players ante 1 chip. Each is dealt one private card.
* Round 1 betting (bet/raise size 2), then one public/community card is
  revealed, then round 2 betting (bet/raise size 4).
* At most two wagers per round (one bet + one raise) -- the "raise cap".
* Showdown: a player whose private rank == public rank has a PAIR and wins.
  Otherwise the higher private rank wins; equal ranks split the pot (net 0).

Information sets: keyed by (own rank, public rank if revealed, betting history).
Suits are collapsed because they are payoff-isomorphic -- a *lossless*
abstraction. This yields exactly 288 information sets, verified by a tree walk
in the tests. 
"""
from __future__ import annotations

from itertools import permutations
from typing import List, Tuple, Hashable, Optional

from .base import State, Game, CHANCE

CHECK_CALL, RAISE, FOLD = "c", "r", "f"
RANK_NAMES = {0: "J", 1: "Q", 2: "K"}
RAISE_CAP = 2  # max wagers per round (1 bet + 1 raise)
BET_SIZE = {0: 2, 1: 4}  # round 0 -> 2 chips, round 1 -> 4 chips

# A round's action string is "closed" (round over, no fold) iff it is one of:
CLOSED = {"cc", "rc", "rrc", "crc", "crrc"}


def _rank(card: int) -> int:
    return card // 2


class LeducState(State):
    __slots__ = ("priv", "board", "r1", "r2", "contrib")

    def __init__(self, priv, board, r1, r2, contrib):
        self.priv: Optional[Tuple[int, int]] = priv  # (card_p0, card_p1) or None
        self.board: Optional[int] = board            # community card index or None
        self.r1: str = r1                            # round-1 betting string
        self.r2: str = r2                            # round-2 betting string
        self.contrib: Tuple[int, int] = contrib      # chips each player put in

    # ---- which round / current action string ---------------------------------
    def _in_round0(self) -> bool:
        return self.board is None and self.r1 not in CLOSED

    def _cur(self) -> str:
        return self.r1 if self.board is None else self.r2

    def _folded(self) -> bool:
        return self.r1.endswith("f") or self.r2.endswith("f")

    # ---- node type -----------------------------------------------------------
    def is_terminal(self) -> bool:
        if self.priv is None:
            return False
        if self._folded():
            return True
        # showdown: round 2 betting closed
        return self.board is not None and self.r2 in CLOSED

    def current_player(self) -> int:
        if self.priv is None:
            return CHANCE                       # deal private cards
        if self.board is None and self.r1 in CLOSED:
            return CHANCE                       # deal the community card
        return len(self._cur()) % 2             # P0 acts first in each round

    # ---- actions -------------------------------------------------------------
    def legal_actions(self) -> List[Hashable]:
        cur = self._cur()
        if cur in ("", "c"):           # no outstanding bet -> check or bet
            return [CHECK_CALL, RAISE]
        if cur in ("r", "cr"):         # facing a bet, may still raise
            return [FOLD, CHECK_CALL, RAISE]
        if cur in ("rr", "crr"):       # raise cap reached -> fold or call only
            return [FOLD, CHECK_CALL]
        raise ValueError(f"legal_actions on non-decision string {cur!r}")

    def chance_outcomes(self) -> List[Tuple[Hashable, float]]:
        if self.priv is None:  # deal two distinct private cards (ordered)
            deals = list(permutations(range(6), 2))   # 30 outcomes
            p = 1.0 / len(deals)
            return [(d, p) for d in deals]
        # deal community card from the 4 remaining
        remaining = [c for c in range(6) if c not in self.priv]
        p = 1.0 / len(remaining)
        return [(c, p) for c in remaining]

    # ---- transitions ---------------------------------------------------------
    def apply(self, action: Hashable) -> "LeducState":
        if self.priv is None:                     # chance: deal privates
            return LeducState(action, None, "", "", (1, 1))
        if self.board is None and self.r1 in CLOSED:   # chance: deal board
            return LeducState(self.priv, action, self.r1, "", self.contrib)

        # betting action
        player = self.current_player()
        round_idx = 0 if self.board is None else 1
        bet = BET_SIZE[round_idx]
        c = list(self.contrib)
        to_call = max(c) - c[player]
        if action == CHECK_CALL:
            c[player] += to_call
        elif action == RAISE:
            c[player] += to_call + bet
        elif action == FOLD:
            pass
        else:
            raise ValueError(action)

        if self.board is None:
            return LeducState(self.priv, None, self.r1 + action, "", tuple(c))
        return LeducState(self.priv, self.board, self.r1, self.r2 + action, tuple(c))

    # ---- payoffs -------------------------------------------------------------
    def returns(self) -> List[float]:
        c0, c1 = self.contrib
        if self._folded():
            folder = (len(self._cur()) - 1) % 2   # last actor folded
            win = c0 if folder == 0 else c1       # winner gains folder's stake
            return [-win, win] if folder == 0 else [win, -win]

        # showdown -- contributions are equal here
        stake = c0
        p0, p1 = self.priv
        r0, r1 = _rank(p0), _rank(p1)
        b = _rank(self.board)
        pair0, pair1 = (r0 == b), (r1 == b)
        if pair0 and not pair1:
            sign = 1
        elif pair1 and not pair0:
            sign = -1
        elif r0 > r1:
            sign = 1
        elif r1 > r0:
            sign = -1
        else:
            sign = 0                              # tie -> split
        return [sign * stake, -sign * stake]

    # ---- information set -----------------------------------------------------
    def information_set_key(self) -> str:
        player = self.current_player()
        own = RANK_NAMES[_rank(self.priv[player])]
        board = RANK_NAMES[_rank(self.board)] if self.board is not None else "-"
        return f"{own}|{board}|{self.r1}|{self.r2}"

    def full_key(self) -> str:
        """Full history (private + board + both betting strings) -- unique per node."""
        return f"{self.priv}|{self.board}|{self.r1}|{self.r2}"


class LeducPoker(Game):
    @property
    def name(self) -> str:
        return "leduc_poker"

    def new_initial_state(self) -> LeducState:
        return LeducState(None, None, "", "", (1, 1))
