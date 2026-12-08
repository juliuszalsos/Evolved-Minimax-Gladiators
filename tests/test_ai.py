import math
import random
from collections import Counter

import pytest

from ai import PICK_WEIGHTS, Difficulty, MinimaxAI
from ai.agent import weighted_pick
from ai.evaluation import evaluate
from ai.search import WIN_SCORE, Searcher, opponent_wins_before_my_turn, search_actions
from engine.actions import Action
from engine.constants import Archetype
from engine.rules import apply_action, is_terminal, legal_actions, winner
from engine.state import GameState


# ---- reference: plain minimax, no pruning, no table ----------------------
def brute_force(state, depth, me, ply=0):
    if is_terminal(state):
        w = winner(state)
        return 0.0 if w is None else (WIN_SCORE - ply if w == me else -WIN_SCORE + ply)
    if depth == 0:
        return evaluate(state, me)
    values = [
        brute_force(apply_action(state, a), depth - 1, me, ply + 1)
        for a in search_actions(state)
    ]
    return max(values) if state.current_player == me else min(values)


def random_states(n, seed):
    """Mid-game positions reached by random play."""
    rng = random.Random(seed)
    states = []
    while len(states) < n:
        s = GameState.new_game(rng.choice(list(Archetype)), rng.choice(list(Archetype)))
        for _ in range(rng.randrange(5, 40)):
            if is_terminal(s):
                break
            s = apply_action(s, rng.choice(legal_actions(s)))
        if not is_terminal(s):
            states.append(s)
    return states


# ---- move generation -----------------------------------------------------
def test_ai_never_considers_out_of_range_attacks(make_state):
    s = make_state(pos=(3, 11))
    assert Action.ATTACK_WEAK in legal_actions(s)           # still legal for the human
    assert not any(a.value.startswith("attack") for a in search_actions(s))
    s = make_state(pos=(5, 7))                               # distance 2: only heavy reaches
    attacks = [a for a in search_actions(s) if a.value.startswith("attack")]
    assert attacks == [Action.ATTACK_STRONG]


def test_ai_drops_wasted_and_duplicate_moves(make_state):
    s = make_state(pos=(13, 14))                             # toward moves go nowhere
    acts = search_actions(s)
    assert Action.STEP_TOWARD not in acts and Action.JUMP_TOWARD not in acts
    s = make_state(pos=(5, 7))                               # jump collides = same tile as step
    acts = search_actions(s)
    assert Action.STEP_TOWARD in acts and Action.JUMP_TOWARD not in acts
    s = make_state(pos=(1, 5))                               # jump away clamps onto step-away tile
    acts = search_actions(s)
    assert Action.STEP_AWAY in acts and Action.JUMP_AWAY not in acts


def test_search_actions_always_include_sleep(make_state):
    for s in random_states(30, seed=1):
        assert Action.SLEEP in search_actions(s)


# ---- search correctness --------------------------------------------------
@pytest.mark.parametrize("seed", range(3))
def test_alpha_beta_matches_plain_minimax(seed):
    for s in random_states(6, seed):
        me = s.current_player
        ranked, _ = Searcher(me).search(s, search_actions(s), max_depth=3, top_k=1)
        assert ranked[0][1] == pytest.approx(brute_force(s, 3, me))


def test_top_three_scores_are_exact():
    for s in random_states(8, seed=7):
        me = s.current_player
        actions = search_actions(s)
        if len(actions) < 3:
            continue
        ranked, _ = Searcher(me).search(s, actions, max_depth=3, top_k=3)
        exact = sorted(
            (brute_force(apply_action(s, a), 2, me, 1) for a in actions), reverse=True
        )
        assert [v for _, v in ranked[:3]] == pytest.approx(exact[:3])


def test_hard_ai_takes_a_winning_hit(make_state):
    s = make_state(pos=(6, 7))
    s.fighters[1].hp, s.fighters[1].shield = 20, 0
    assert MinimaxAI(depth=4).choose_action(s) in (Action.ATTACK_MEDIUM, Action.ATTACK_STRONG)


def test_search_plays_both_rogue_bonus_actions(make_state):
    # One heavy hit (45) cannot kill 60 HP, but the Rogue's bonus turn allows two.
    s = make_state(player=Archetype.ROGUE, ai=Archetype.BRUISER, pos=(6, 7))
    s.fighters[0].turns_taken = 2
    s.fighters[1].hp, s.fighters[1].shield = 60, 0
    result = MinimaxAI(depth=2).analyse(s)
    assert result.action is Action.ATTACK_STRONG
    assert result.ranked[0][1] > WIN_SCORE - 100


def test_ai_works_for_either_seat(make_state):
    s = make_state(pos=(6, 7))
    s.current_player = 1
    s.fighters[0].hp, s.fighters[0].shield = 20, 0
    assert MinimaxAI(depth=3).choose_action(s) in (Action.ATTACK_MEDIUM, Action.ATTACK_STRONG)


def test_time_limit_still_returns_a_legal_move():
    s = GameState.new_game(Archetype.ROGUE, Archetype.PALADIN)
    result = MinimaxAI(depth=30, time_limit=0.05).analyse(s)
    assert result.action in legal_actions(s) and result.depth >= 1


def test_forced_sleep_skips_the_search(make_state):
    s = make_state()
    s.fighters[0].stamina = 0
    result = MinimaxAI(depth=10).analyse(s)
    assert result.action is Action.SLEEP and result.nodes == 0


def test_hard_is_deterministic():
    s = random_states(1, seed=3)[0]
    picks = {MinimaxAI(depth=4, seed=i).choose_action(s) for i in range(5)}
    assert len(picks) == 1


# ---- difficulty ----------------------------------------------------------
def test_pick_weights_match_the_design():
    assert PICK_WEIGHTS[Difficulty.HARD] == (1.0,)
    assert PICK_WEIGHTS[Difficulty.MEDIUM] == (0.20, 0.40, 0.40)
    assert PICK_WEIGHTS[Difficulty.EASY] == (0.05, 0.30, 0.65)
    assert PICK_WEIGHTS[Difficulty.SIMULATION] == (0.50, 0.30, 0.20)
    for w in PICK_WEIGHTS.values():
        assert math.isclose(sum(w), 1.0)


def test_weighted_pick_frequencies_and_short_lists():
    rng = random.Random(0)
    counts = Counter(weighted_pick(5, PICK_WEIGHTS[Difficulty.EASY], rng) for _ in range(20000))
    assert counts[2] / 20000 == pytest.approx(0.65, abs=0.02)
    assert counts[0] / 20000 == pytest.approx(0.05, abs=0.01)
    assert {weighted_pick(1, PICK_WEIGHTS[Difficulty.EASY], rng) for _ in range(50)} == {0}
    assert {weighted_pick(2, PICK_WEIGHTS[Difficulty.EASY], rng) for _ in range(200)} == {0, 1}


@pytest.mark.parametrize("difficulty", [Difficulty.EASY, Difficulty.MEDIUM])
def test_easy_and_medium_never_pick_a_move_that_loses_next_turn(make_state, difficulty):
    # AI (Rogue, low HP) is adjacent to a Bruiser with stamina to spare.
    s = make_state(player=Archetype.BRUISER, ai=Archetype.ROGUE, pos=(6, 7))
    s.current_player = 1
    s.fighters[1].hp, s.fighters[1].shield = 20, 0
    unsafe = {
        a for a in search_actions(s)
        if opponent_wins_before_my_turn(apply_action(s, a), 1)
    }
    safe = set(search_actions(s)) - unsafe
    assert unsafe and safe
    for seed in range(40):
        assert MinimaxAI(depth=3, difficulty=difficulty, seed=seed).choose_action(s) in safe


def test_medium_and_easy_play_lower_ranked_moves_sometimes():
    s = random_states(1, seed=11)[0]
    for difficulty in (Difficulty.MEDIUM, Difficulty.EASY):
        ranks = {
            MinimaxAI(depth=3, difficulty=difficulty, seed=i).analyse(s).pick_rank
            for i in range(40)
        }
        assert ranks - {0}, difficulty


# ---- full games ----------------------------------------------------------
@pytest.mark.parametrize("difficulty", list(Difficulty))
def test_ai_vs_ai_games_finish(difficulty):
    s = GameState.new_game(Archetype.PALADIN, Archetype.ROGUE)
    ais = [MinimaxAI(depth=3, difficulty=difficulty, seed=1), MinimaxAI(depth=3, difficulty=difficulty, seed=2)]
    while not is_terminal(s):
        s = apply_action(s, ais[s.current_player].choose_action(s))
    assert is_terminal(s)


# ---- passivity -------------------------------------------------------------
def test_ai_never_passes_with_an_idle_sleep():
    for p in Archetype:
        for q in Archetype:
            s = GameState.new_game(p, q)
            for difficulty in Difficulty:
                for seed in range(5):
                    a = MinimaxAI(depth=4, difficulty=difficulty, seed=seed).choose_action(s)
                    assert a is not Action.SLEEP


def test_paladin_sleep_is_not_idle_when_shield_can_regenerate():
    s = GameState.new_game(Archetype.PALADIN, Archetype.BRUISER)
    from ai.search import sleep_is_idle
    assert sleep_is_idle(s)
    s.fighters[0].shield = 50
    assert not sleep_is_idle(s)


def test_exact_ties_are_broken_by_immediate_progress():
    # At the start, jumping toward ties with waiting moves in search score;
    # the immediate position must put it first.
    s = GameState.new_game(Archetype.PALADIN, Archetype.ROGUE)
    s.current_player = 1
    assert MinimaxAI(depth=6).choose_action(s) is Action.JUMP_TOWARD


def test_only_simulation_ai_gets_impatient():
    s = GameState.new_game(Archetype.BRUISER, Archetype.PALADIN)
    s.quiet_turns = 8
    from ai.agent import IMPATIENCE
    base = MinimaxAI().weights.aggression
    sim = MinimaxAI(difficulty=Difficulty.SIMULATION).effective_weights(s)
    assert sim.aggression == pytest.approx(base * (1 + IMPATIENCE * 8))
    for difficulty in (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD):
        assert MinimaxAI(difficulty=difficulty).effective_weights(s).aggression == base
    s.quiet_turns = 0
    assert MinimaxAI(difficulty=Difficulty.SIMULATION).effective_weights(s).aggression == base