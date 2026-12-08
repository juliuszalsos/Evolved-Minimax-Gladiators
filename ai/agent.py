"""The AI opponent: runs the search, then picks a move by difficulty.

Difficulty = how the AI chooses among its top three moves (best / 2nd / 3rd):

    HARD        100 /  0 /  0   always the best move
    MEDIUM       20 / 40 / 40   } never a move that lets the opponent win on
    EASY          5 / 30 / 65   } their very next turn (if a safe one exists)
    SIMULATION   50 / 30 / 20   used by the GA's headless AI-vs-AI games, so
                                 games are human-like and not identical replays

SIMULATION is also impatient: its reward for being close to the opponent
grows with every turn in which nobody has taken damage (IMPATIENCE). Two
careful AIs otherwise hover just outside heavy-attack range forever, since
stepping in first gives the other a free hit, and stalled games would look
"balanced" to the GA without proving anything. Human games use the crowd
rule (engine anti-stall) instead.

If fewer than three moves are available, the weights of the missing ranks
are dropped and the rest renormalised. Search depth is separate from
difficulty and can be set freely (the CLI lets the player choose it).
"""

import random
import time
from dataclasses import dataclass, field, replace
from enum import Enum

from engine.actions import Action
from engine.rules import apply_action
from engine.state import GameState

from .evaluation import DEFAULT_WEIGHTS, EvalWeights
from .search import Searcher, opponent_wins_before_my_turn, search_actions, sleep_is_idle


class Difficulty(Enum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"
    SIMULATION = "Simulation"


# Levels that never pick a move losing on the opponent's very next turn.
# Hard needs no filter: the full search already avoids those moves.
SAFE_DIFFICULTIES = frozenset({Difficulty.EASY, Difficulty.MEDIUM})

PICK_WEIGHTS = {
    Difficulty.HARD: (1.0,),
    Difficulty.MEDIUM: (0.20, 0.40, 0.40),
    Difficulty.EASY: (0.05, 0.30, 0.65),
    Difficulty.SIMULATION: (0.50, 0.30, 0.20),
}


# SIMULATION only: aggression weight x (1 + IMPATIENCE x quiet turns).
IMPATIENCE = 0.5


@dataclass
class SearchResult:
    action: Action
    ranked: list[tuple[Action, float]]   # best first; top entries have exact scores
    depth: int                           # deepest fully completed search depth
    nodes: int
    seconds: float
    pick_rank: int                       # 0 = best move was played


def weighted_pick(n_candidates: int, weights: tuple[float, ...], rng: random.Random) -> int:
    """Index of the chosen candidate (0 = best)."""
    usable = weights[: max(1, min(n_candidates, len(weights)))]
    if len(usable) == 1:
        return 0
    return rng.choices(range(len(usable)), weights=usable)[0]


@dataclass
class MinimaxAI:
    depth: int = 6
    difficulty: Difficulty = Difficulty.HARD
    seed: int | None = None
    time_limit: float | None = None      # seconds per move; None = no limit
    weights: EvalWeights = DEFAULT_WEIGHTS
    rng: random.Random = field(init=False, repr=False)

    def __post_init__(self):
        if self.depth < 1:
            raise ValueError("depth must be at least 1")
        self.rng = random.Random(self.seed)

    def effective_weights(self, state: GameState) -> EvalWeights:
        """Evaluation weights for this move (adds impatience in SIMULATION)."""
        if self.difficulty is not Difficulty.SIMULATION or state.quiet_turns <= 0:
            return self.weights
        boost = 1 + IMPATIENCE * state.quiet_turns
        return replace(self.weights, aggression=self.weights.aggression * boost)

    def choose_action(self, state: GameState) -> Action:
        return self.analyse(state).action

    def analyse(self, state: GameState) -> SearchResult:
        start = time.perf_counter()
        me = state.current_player
        actions = search_actions(state)
        if not actions:
            raise ValueError("No legal actions: the game is over")
        # Never pass the turn with a Sleep that does nothing: it is how two
        # AIs stall until the turn cap. (Inside the search the opponent may
        # still pass, because a human can.)
        if Action.SLEEP in actions and len(actions) > 1 and sleep_is_idle(state):
            actions.remove(Action.SLEEP)
        if len(actions) == 1:
            return SearchResult(actions[0], [(actions[0], 0.0)], 0, 0, 0.0, 0)

        if self.difficulty in SAFE_DIFFICULTIES:
            safe = [
                a for a in actions
                if not opponent_wins_before_my_turn(apply_action(state, a, validate=False), me)
            ]
            actions = safe or actions

        weights = PICK_WEIGHTS[self.difficulty]
        deadline = start + self.time_limit if self.time_limit else None
        searcher = Searcher(me, self.effective_weights(state), deadline)
        ranked, depth = searcher.search(state, actions, self.depth, top_k=len(weights))

        rank = weighted_pick(len(ranked), weights, self.rng)
        return SearchResult(
            action=ranked[rank][0],
            ranked=ranked,
            depth=depth,
            nodes=searcher.nodes,
            seconds=time.perf_counter() - start,
            pick_rank=rank,
        )