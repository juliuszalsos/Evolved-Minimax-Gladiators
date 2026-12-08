"""Minimax AI with alpha-beta pruning.

    from ai import MinimaxAI, Difficulty
    ai = MinimaxAI(depth=6, difficulty=Difficulty.HARD)
    action = ai.choose_action(state)
"""

from .agent import PICK_WEIGHTS, Difficulty, MinimaxAI, SearchResult

__all__ = ["Difficulty", "MinimaxAI", "PICK_WEIGHTS", "SearchResult"]