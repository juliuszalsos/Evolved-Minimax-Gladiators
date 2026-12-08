"""Heuristic score of a non-terminal position, from one fighter's point of view.

Positive = good for `me`. Three terms, each roughly in [-1, 1] before weighting:

  * Effective HP %   - (HP + shield) over starting (HP + shield), mine minus
                       theirs. The main term, and the same measure that decides
                       a game at the turn cap.
  * Stamina %        - stamina over max stamina, mine minus theirs. Stamina is
                       future damage, and running dry forces a Sleep.
  * Spacing          - the fighter with more stamina wants to be close (it can
                       attack), the tired one wants room to recover. Scaled by
                       the stamina difference so it vanishes when even.
  * Aggression       - a flat reward for being close. Without it neither side
                       will spend stamina to approach (no hit is visible from
                       8 tiles away, even at depth 10) and two AIs sleep until
                       the turn cap. Deliberately NOT zero-sum: each AI likes
                       closing in from its own point of view.

The weights are deliberately simple and live in EvalWeights so they can be
tuned without touching the search.
"""

from dataclasses import dataclass

from engine import constants as c
from engine.rules import effective_hp_pct
from engine.state import GameState

MAX_DISTANCE = c.BOARD_SIZE - 1


@dataclass(frozen=True)
class EvalWeights:
    ehp: float = 1000.0
    stamina: float = 150.0
    spacing: float = 60.0
    aggression: float = 200.0


DEFAULT_WEIGHTS = EvalWeights()


def evaluate(state: GameState, me: int, w: EvalWeights = DEFAULT_WEIGHTS) -> float:
    mine, theirs = state.fighters[me], state.fighters[1 - me]

    ehp = effective_hp_pct(mine) - effective_hp_pct(theirs)
    stamina = mine.stamina / mine.max_stamina - theirs.stamina / theirs.max_stamina
    closeness = 1 - (state.distance - 1) / (MAX_DISTANCE - 1)   # 1 adjacent .. 0 far
    spacing = stamina * closeness

    return (
        w.ehp * ehp
        + w.stamina * stamina
        + w.spacing * spacing
        + w.aggression * closeness
    )