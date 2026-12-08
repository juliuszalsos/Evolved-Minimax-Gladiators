"""Alpha-beta Minimax search.

Design notes
  * Max/min is decided by whose turn it is (state.current_player), not by
    alternating depth, because the Rogue sometimes acts twice in a row.
    Depth counts single actions (plies), bonus actions included.
  * Iterative deepening (depth 1, 2, ... N) with a transposition table: each
    pass fills the table with best moves that order the next, deeper pass.
  * The root can return exact scores for the top-k moves (k=3 for the
    weighted difficulty levels), not just the single best. Moves that cannot
    make the top k are only proven to be worse (an upper bound).
  * search_actions() trims moves that can never be better than another legal
    move, which shrinks the tree without changing the result:
      - attacks with the target out of range (Sleep is strictly better:
        same position, gains stamina instead of spending it);
      - movement that does not change the tile (same argument);
      - movement that lands on the same tile as a cheaper movement
        (e.g. a jump that collides and stops where a step would).
    The human player keeps all of these; only the AI never considers them.
  * Ties at the root are broken by the position right after the move: two
    moves can reach the same positions within the horizon ("sleep now,
    approach later" vs "approach now"), and the one that makes progress
    immediately should rank higher.
"""

import math
import time

from engine import constants as c
from engine.actions import ATTACK_RANGE, Action, is_attack, is_movement
from engine.rules import apply_action, is_terminal, legal_actions, movement_cost, resolve_move, winner
from engine.state import GameState

from .evaluation import DEFAULT_WEIGHTS, EvalWeights, evaluate

WIN_SCORE = 1_000_000.0
MATE_BAND = 10_000.0        # scores beyond WIN_SCORE - MATE_BAND are decided games
INF = math.inf

EXACT, LOWER, UPPER = 0, 1, 2
TIE_EPSILON = 1e-6

# Try the most forcing actions first: better ordering = more pruning.
_ORDER = {
    Action.ATTACK_STRONG: 0,
    Action.ATTACK_MEDIUM: 1,
    Action.ATTACK_WEAK: 2,
    Action.JUMP_TOWARD: 3,
    Action.STEP_TOWARD: 4,
    Action.SLEEP: 5,
    Action.STEP_AWAY: 6,
    Action.JUMP_AWAY: 7,
}


class SearchTimeout(Exception):
    pass


def search_actions(state: GameState) -> list[Action]:
    """Legal actions minus those that can never beat another legal action."""
    actions = legal_actions(state)
    if len(actions) <= 1:
        return actions
    idx = state.current_player
    me = state.fighters[idx]
    keep: list[Action] = []
    best_move_to: dict[int, tuple[Action, float]] = {}
    for action in actions:
        if is_attack(action):
            if state.distance <= ATTACK_RANGE[action]:
                keep.append(action)
        elif is_movement(action):
            tile = resolve_move(state, idx, action)
            if tile == me.position:
                continue
            cost = movement_cost(me, action)
            current = best_move_to.get(tile)
            if current is None or cost < current[1]:
                best_move_to[tile] = (action, cost)
        else:
            keep.append(action)  # Sleep
    keep.extend(action for action, _ in best_move_to.values())
    keep.sort(key=_ORDER.__getitem__)
    return keep


def sleep_is_idle(state: GameState) -> bool:
    """True if Sleep would change nothing for the active fighter (full stamina,
    and no shield to regenerate). Such a Sleep only passes the turn."""
    me = state.active
    if me.stamina < me.max_stamina:
        return False
    return me.stats.sleep_shield_regen == 0 or me.shield >= me.max_shield


def state_key(state: GameState) -> tuple:
    """Everything that affects the rest of the game (balance is fixed per search)."""
    a, b = state.fighters
    ia, ib = a.stats.bonus_move_interval, b.stats.bonus_move_interval
    return (
        a.position, a.hp, a.shield, a.stamina, a.turns_taken % ia if ia else 0,
        b.position, b.hp, b.shield, b.stamina, b.turns_taken % ib if ib else 0,
        state.current_player, state.turn_count, state.bonus_phase,
        # Quiet turns only change the game when the crowd rule is on, and
        # only up to the point where the walls start moving.
        min(state.quiet_turns, c.ANTI_STALL_QUIET_TURNS) if state.anti_stall else 0,
        state.arena_lo, state.arena_hi,
    )


def _to_tt(score: float, ply: int) -> float:
    """Store decided-game scores relative to the node, not the root."""
    if score > WIN_SCORE - MATE_BAND:
        return score + ply
    if score < -WIN_SCORE + MATE_BAND:
        return score - ply
    return score


def _from_tt(score: float, ply: int) -> float:
    if score > WIN_SCORE - MATE_BAND:
        return score - ply
    if score < -WIN_SCORE + MATE_BAND:
        return score + ply
    return score


class Searcher:
    """One search from `me`'s point of view. Holds the transposition table."""

    def __init__(
        self,
        me: int,
        weights: EvalWeights = DEFAULT_WEIGHTS,
        deadline: float | None = None,
    ):
        self.me = me
        self.weights = weights
        self.deadline = deadline
        self.tt: dict[tuple, tuple[int, int, float, Action | None]] = {}
        self.nodes = 0
        self._can_time_out = False

    # ---- scoring -----------------------------------------------------------
    def terminal_score(self, state: GameState, ply: int) -> float:
        result = winner(state)
        if result is None:
            return 0.0
        # Prefer faster wins and slower losses.
        return WIN_SCORE - ply if result == self.me else -WIN_SCORE + ply

    # ---- recursive alpha-beta ------------------------------------------------
    def value(self, state: GameState, depth: int, alpha: float, beta: float, ply: int) -> float:
        self.nodes += 1
        if self._can_time_out and self.nodes & 1023 == 0 and time.perf_counter() > self.deadline:
            raise SearchTimeout

        if is_terminal(state):
            return self.terminal_score(state, ply)
        if depth == 0:
            return evaluate(state, self.me, self.weights)

        key = state_key(state)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_flag, e_score, tt_move = entry
            if e_depth >= depth:
                score = _from_tt(e_score, ply)
                if e_flag == EXACT:
                    return score
                if e_flag == LOWER:
                    alpha = max(alpha, score)
                else:
                    beta = min(beta, score)
                if alpha >= beta:
                    return score

        actions = search_actions(state)
        if tt_move is not None and tt_move in actions:
            actions.remove(tt_move)
            actions.insert(0, tt_move)

        alpha0, beta0 = alpha, beta
        maximizing = state.current_player == self.me
        best_move = None
        if maximizing:
            best = -INF
            for action in actions:
                v = self.value(apply_action(state, action, validate=False), depth - 1, alpha, beta, ply + 1)
                if v > best:
                    best, best_move = v, action
                    if v > alpha:
                        alpha = v
                        if alpha >= beta:
                            break
        else:
            best = INF
            for action in actions:
                v = self.value(apply_action(state, action, validate=False), depth - 1, alpha, beta, ply + 1)
                if v < best:
                    best, best_move = v, action
                    if v < beta:
                        beta = v
                        if alpha >= beta:
                            break

        if best <= alpha0:
            flag = UPPER
        elif best >= beta0:
            flag = LOWER
        else:
            flag = EXACT
        self.tt[key] = (depth, flag, _to_tt(best, ply), best_move)
        return best

    # ---- root ---------------------------------------------------------------
    def rank_root(
        self, state: GameState, actions: list[Action], depth: int, top_k: int
    ) -> list[tuple[Action, float]]:
        """Score every root action; the best `top_k` scores are exact.

        A move is searched with the window (k-th best so far, +inf): if it
        cannot beat the current k-th best it fails low quickly and keeps an
        upper-bound score, which is enough to rank it below the top k.
        """
        scored: list[tuple[Action, float, float]] = []
        for action in actions:
            child = apply_action(state, action, validate=False)
            if len(scored) < top_k:
                floor = -INF
            else:
                # Slightly below the k-th best, so moves that tie it still get
                # an exact score (needed to break the tie correctly).
                floor = sorted((s for _, s, _ in scored), reverse=True)[top_k - 1] - TIE_EPSILON
            score = self.value(child, depth - 1, floor, INF, 1)
            scored.append((action, score, self._immediate(child)))
        # Best search score first; exact ties go to the better immediate position.
        scored.sort(key=lambda t: (round(t[1], 6), t[2]), reverse=True)
        return [(action, score) for action, score, _ in scored]

    def _immediate(self, child: GameState) -> float:
        if is_terminal(child):
            return self.terminal_score(child, 1)
        return evaluate(child, self.me, self.weights)

    def search(
        self, state: GameState, actions: list[Action], max_depth: int, top_k: int
    ) -> tuple[list[tuple[Action, float]], int]:
        """Iterative deepening. Returns (ranked moves, deepest completed depth)."""
        ranked: list[tuple[Action, float]] = []
        completed = 0
        order = list(actions)
        for depth in range(1, max_depth + 1):
            # Depth 1 always completes, so there is always a move to play.
            self._can_time_out = self.deadline is not None and depth > 1
            try:
                ranked = self.rank_root(state, order, depth, top_k)
            except SearchTimeout:
                break
            completed = depth
            order = [action for action, _ in ranked]
            if ranked and abs(ranked[0][1]) > WIN_SCORE - MATE_BAND and top_k == 1:
                break   # forced result found; deeper search cannot change it
        return ranked, completed


def opponent_wins_before_my_turn(state: GameState, me: int) -> bool:
    """True if the opponent can force a win before `me` acts again.

    Covers the opponent's whole turn, including a Rogue bonus action. Used by
    Easy to never pick a move that loses on the very next turn.
    """
    if is_terminal(state):
        return winner(state) == 1 - me
    if state.current_player == me:
        return False
    return any(
        opponent_wins_before_my_turn(apply_action(state, a, validate=False), me)
        for a in search_actions(state)
    )


__all__ = [
    "Searcher",
    "SearchTimeout",
    "WIN_SCORE",
    "opponent_wins_before_my_turn",
    "search_actions",
    "sleep_is_idle",
    "state_key",
]