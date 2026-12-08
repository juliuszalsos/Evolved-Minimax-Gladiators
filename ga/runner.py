"""Headless AI-vs-AI games, run in parallel.

Both fighters use the SIMULATION AI (weighted top-3 picks plus impatience),
so repeated games of the same matchup differ. Every matchup is played with
each class moving first in half of the games.

On Windows, multiprocessing starts fresh Python processes, so code that
creates a Runner must sit under `if __name__ == "__main__":` (the
`python -m ga` entry point does this).
"""

import os
import random
from dataclasses import dataclass
from multiprocessing import Pool

from ai import Difficulty, MinimaxAI
from engine.archetypes import Archetype
from engine.config import BalanceConfig
from engine.rules import apply_action, is_terminal, winner
from engine.state import GameState

from .fitness import MATCHUPS, Evaluation


@dataclass(frozen=True)
class GameTask:
    key: object                  # whose evaluation this game belongs to
    balance: BalanceConfig
    matchup: tuple               # (class a, class b), as in fitness.MATCHUPS
    a_first: bool                # True: class a is fighter 0 and moves first
    depth: int
    seed: int


@dataclass(frozen=True)
class GameOutcome:
    key: object
    matchup: tuple
    a_first: bool
    winner: Archetype | None
    timeout: bool
    turns: int


def play_game(task: GameTask) -> GameOutcome:
    a, b = task.matchup
    first, second = (a, b) if task.a_first else (b, a)
    state = GameState.new_game(first, second, balance=task.balance)
    ais = (
        MinimaxAI(task.depth, Difficulty.SIMULATION, seed=task.seed),
        MinimaxAI(task.depth, Difficulty.SIMULATION, seed=task.seed + 1),
    )
    while not is_terminal(state):
        state = apply_action(state, ais[state.current_player].choose_action(state))
    w = winner(state)
    return GameOutcome(
        key=task.key,
        matchup=task.matchup,
        a_first=task.a_first,
        winner=None if w is None else state.fighters[w].archetype,
        timeout=not any(f.is_dead for f in state.fighters),
        turns=state.turn_count,
    )


def matchup_tasks(
    key, balance: BalanceConfig, games_per_seat: int, depth: int, rng: random.Random
) -> list[GameTask]:
    """Every cross-class matchup, `games_per_seat` games with each class first."""
    tasks = []
    for matchup in MATCHUPS:
        for _ in range(games_per_seat):
            for a_first in (True, False):
                tasks.append(GameTask(key, balance, matchup, a_first, depth, rng.randrange(2**31)))
    return tasks


def collect(outcomes) -> dict:
    """Group outcomes into one Evaluation per key."""
    evaluations: dict = {}
    for o in outcomes:
        ev = evaluations.setdefault(o.key, Evaluation())
        a, _ = o.matchup
        winner_is_a = None if o.winner is None else o.winner is a
        ev.records[o.matchup].add(winner_is_a, o.timeout, o.turns, o.a_first)
    return evaluations


def default_workers() -> int:
    return max(1, os.cpu_count() or 1)


class Runner:
    """Plays batches of games on `workers` processes (1 = no subprocesses)."""

    def __init__(self, workers: int | None = None):
        self.workers = workers or default_workers()
        self._pool = Pool(self.workers) if self.workers > 1 else None

    def run(self, tasks: list[GameTask]) -> list[GameOutcome]:
        if not tasks:
            return []
        if self._pool is None:
            return [play_game(t) for t in tasks]
        return list(self._pool.imap_unordered(play_game, tasks, chunksize=1))

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def terminate(self) -> None:
        if self._pool is not None:
            self._pool.terminate()
            self._pool.join()
            self._pool = None

    def __enter__(self) -> "Runner":
        return self

    def __exit__(self, exc_type, *_) -> None:
        if exc_type is None:
            self.close()
        else:
            self.terminate()