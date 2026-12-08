"""Win-rate bookkeeping and the fitness function.

    Fitness(x) = -[ RMS(x) + 0.5 * MaxDev(x) + 0.5 * T(x) + 0.05 * D(x) ]

  w_m     win rate of the first-named class in matchup m (P vs B, P vs R,
          B vs R), a draw counting half; each class moves first in half
          the games
  RMS     root mean square of (w_m - 0.5) over the three matchups
  MaxDev  largest |w_m - 0.5| (the worst matchup)
  T       fraction of games that ended at the turn cap
  D       average change from baseline, as a fraction of the allowed change

0 is perfect; the GA pushes fitness up toward 0.
"""

import math
from dataclasses import dataclass, field

from engine.archetypes import Archetype

P, B, R = Archetype.PALADIN, Archetype.BRUISER, Archetype.ROGUE
MATCHUPS = ((P, B), (P, R), (B, R))
MATCHUP_LABELS = {m: f"{m[0].value} vs {m[1].value}" for m in MATCHUPS}
MATCHUP_SHORT = {(P, B): "PB", (P, R): "PR", (B, R): "BR"}

W_MAX_DEV = 0.5
W_TIMEOUT = 0.5
W_DISTANCE = 0.05
Z_95 = 1.96


@dataclass
class MatchupRecord:
    """Pooled results of one matchup (first-named class = 'a')."""

    games: int = 0
    wins_a: int = 0
    wins_b: int = 0
    draws: int = 0
    timeouts: int = 0
    turns: int = 0
    games_a_first: int = 0       # games where class a moved first...
    wins_a_first: int = 0        # ...and how many of those a won
    first_mover_wins: int = 0    # games won by whichever fighter moved first

    def add(self, winner_is_a: bool | None, timeout: bool, turns: int, a_first: bool) -> None:
        self.games += 1
        self.turns += turns
        self.timeouts += timeout
        if winner_is_a is None:
            self.draws += 1
        elif winner_is_a:
            self.wins_a += 1
        else:
            self.wins_b += 1
        if a_first:
            self.games_a_first += 1
            self.wins_a_first += winner_is_a is True
        if winner_is_a is not None and winner_is_a == a_first:
            self.first_mover_wins += 1

    def merge(self, other: "MatchupRecord") -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    @property
    def win_rate(self) -> float:
        return (self.wins_a + 0.5 * self.draws) / self.games if self.games else 0.5

    @property
    def margin(self) -> float:
        """95% margin of error of win_rate (normal approximation)."""
        if not self.games:
            return 0.5
        p = min(0.95, max(0.05, self.win_rate))
        return Z_95 * math.sqrt(p * (1 - p) / self.games)

    @property
    def avg_turns(self) -> float:
        return self.turns / self.games if self.games else 0.0


@dataclass
class Evaluation:
    """All games played so far by one stat set, pooled across generations."""

    records: dict = field(default_factory=lambda: {m: MatchupRecord() for m in MATCHUPS})

    def merge(self, other: "Evaluation") -> None:
        for m in MATCHUPS:
            self.records[m].merge(other.records[m])

    @property
    def games(self) -> int:
        return sum(r.games for r in self.records.values())

    @property
    def timeout_rate(self) -> float:
        g = self.games
        return sum(r.timeouts for r in self.records.values()) / g if g else 0.0

    def win_rate(self, matchup) -> float:
        return self.records[matchup].win_rate

    def class_win_rates(self) -> dict:
        """Each class's average win rate over its two cross-class matchups."""
        rates = {a: [] for a in Archetype}
        for (a, b), rec in self.records.items():
            rates[a].append(rec.win_rate)
            rates[b].append(1 - rec.win_rate)
        return {a: sum(v) / len(v) for a, v in rates.items()}


@dataclass(frozen=True)
class Fitness:
    rms: float
    max_dev: float
    timeout: float
    distance: float

    @property
    def value(self) -> float:
        return -(
            self.rms
            + W_MAX_DEV * self.max_dev
            + W_TIMEOUT * self.timeout
            + W_DISTANCE * self.distance
        )


def fitness_from_rates(win_rates, timeout_rate: float, distance: float) -> Fitness:
    devs = [w - 0.5 for w in win_rates]
    rms = math.sqrt(sum(d * d for d in devs) / len(devs))
    return Fitness(rms, max(abs(d) for d in devs), timeout_rate, distance)


def score(evaluation: Evaluation, distance: float) -> Fitness:
    return fitness_from_rates(
        [evaluation.win_rate(m) for m in MATCHUPS], evaluation.timeout_rate, distance
    )