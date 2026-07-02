"""
Monte-Carlo hand-equity features for card abstraction.

To shrink a game like Texas Hold'em (10^13+ information sets) to something
solvable, we *bucket* strategically similar hands and solve the abstract game.
The classic feature for bucketing is hand strength:

    E[HS]  -- expected probability of winning a showdown against a uniformly
              random opponent hand over a random run-out of the board.
    E[HS^2]-- the second moment of per-board equity; captures the *variance* of
              a hand's strength across boards, i.e. how "drawy" it is. Two hands
              with the same E[HS] but different E[HS^2] play very differently,
              so using both as features separates made hands from draws.

These are exactly the features used in the Potential-Aware / Expected Hand
Strength abstraction literature (Gilpin & Sandholm; Johanson et al.). Here we
compute them for the 169 strategically-distinct pre-flop starting hands
(13 pairs + 78 suited + 78 off-suit) -- the entry point for "scaling toward
heads-up limit Hold'em".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List
import numpy as np
from treys import Card, Evaluator

_EVAL = Evaluator()
_RANKS = "23456789TJQKA"           # index 0..12  -> rank char
_SUITS = "shdc"


def _full_deck() -> List[int]:
    return [Card.new(r + s) for r in _RANKS for s in _SUITS]


@dataclass
class HandFeature:
    label: str          # e.g. "AKs", "QQ", "T9o"
    r1: int             # high rank index (0..12)
    r2: int             # low rank index
    suited: bool
    e_hs: float         # expected hand strength
    e_hs2: float        # second moment of per-board equity


def _canonical_hands() -> List[tuple]:
    """All 169 canonical pre-flop hands as (r1, r2, suited, label)."""
    out = []
    for hi in range(12, -1, -1):
        for lo in range(hi, -1, -1):
            r_hi, r_lo = _RANKS[hi], _RANKS[lo]
            if hi == lo:
                out.append((hi, lo, False, r_hi + r_lo))          # pair
            else:
                out.append((hi, lo, True, r_hi + r_lo + "s"))     # suited
                out.append((hi, lo, False, r_hi + r_lo + "o"))    # offsuit
    return out


def _hole_cards(r1: int, r2: int, suited: bool):
    """Concrete two-card representative for a canonical hand."""
    if r1 == r2:                       # pair: two different suits
        return [Card.new(_RANKS[r1] + "s"), Card.new(_RANKS[r2] + "h")]
    if suited:
        return [Card.new(_RANKS[r1] + "s"), Card.new(_RANKS[r2] + "s")]
    return [Card.new(_RANKS[r1] + "s"), Card.new(_RANKS[r2] + "h")]


def hand_equity(r1: int, r2: int, suited: bool,
                board_samples: int = 120, opp_samples: int = 40,
                rng: np.random.Generator | None = None) -> tuple:
    """Return (E[HS], E[HS^2]) for a hole hand via nested Monte-Carlo."""
    rng = rng or np.random.default_rng()
    hole = _hole_cards(r1, r2, suited)
    deck = [c for c in _full_deck() if c not in hole]

    sum_hs = 0.0
    sum_hs2 = 0.0
    for _ in range(board_samples):
        rng.shuffle(deck)
        board = deck[:5]
        remaining = deck[5:]
        my_score = _EVAL.evaluate(board, hole)   # lower == stronger
        wins = 0.0
        # opponent hands drawn without replacement from what's left
        idx = 0
        for _ in range(opp_samples):
            opp = remaining[idx:idx + 2]
            idx += 2
            if idx + 2 > len(remaining):
                idx = 0
                rng.shuffle(remaining)
            opp_score = _EVAL.evaluate(board, opp)
            if my_score < opp_score:
                wins += 1.0
            elif my_score == opp_score:
                wins += 0.5
        hs = wins / opp_samples
        sum_hs += hs
        sum_hs2 += hs * hs
    return sum_hs / board_samples, sum_hs2 / board_samples


def compute_all_169(board_samples: int = 120, opp_samples: int = 40,
                    seed: int = 0) -> List[HandFeature]:
    """Compute equity features for every canonical pre-flop hand."""
    rng = np.random.default_rng(seed)
    feats: List[HandFeature] = []
    for (r1, r2, suited, label) in _canonical_hands():
        e_hs, e_hs2 = hand_equity(r1, r2, suited, board_samples,
                                  opp_samples, rng)
        feats.append(HandFeature(label, r1, r2, suited, e_hs, e_hs2))
    return feats
