import random

import pytest

from engine import constants as c
from engine.actions import Action
from engine.constants import Archetype
from engine.rules import apply_action, is_terminal, legal_actions
from engine.state import GameState


def sleep_turns(state, n):
    for _ in range(n):
        state = apply_action(state, Action.SLEEP)
    return state


def test_quiet_turns_count_up_and_reset_on_a_hit(make_state):
    s = sleep_turns(make_state(pos=(6, 7)), 4)
    assert s.quiet_turns == 4
    s = apply_action(s, Action.ATTACK_WEAK)
    assert s.quiet_turns == 0
    s = apply_action(s, Action.SLEEP)
    assert s.quiet_turns == 1


def test_a_missed_attack_does_not_reset_quiet_turns(make_state):
    s = sleep_turns(make_state(pos=(3, 11)), 2)
    s = apply_action(s, Action.ATTACK_STRONG)
    assert s.quiet_turns == 3


def test_rogue_bonus_turn_with_a_hit_counts_as_one_damaging_turn(make_state):
    s = make_state(player=Archetype.ROGUE, pos=(6, 7))
    s.fighters[0].turns_taken = 2
    s.quiet_turns = 5
    s = apply_action(s, Action.ATTACK_WEAK)      # bonus phase begins
    assert s.bonus_phase
    s = apply_action(s, Action.STEP_AWAY)        # bonus action, no hit
    assert s.quiet_turns == 0


def quiet_crowd_game(pos, quiet, player=Archetype.BRUISER, ai=Archetype.BRUISER):
    s = GameState.new_game(player, ai, anti_stall=True)
    s.fighters[0].position, s.fighters[1].position = pos
    s.quiet_turns = quiet
    return s


def test_arena_never_shrinks_when_rule_is_off(make_state):
    s = sleep_turns(make_state(), 30)
    assert (s.arena_lo, s.arena_hi) == (0, 14) and not s.crowd_closing_in


def test_walls_start_moving_after_the_quiet_turns():
    s = quiet_crowd_game((5, 9), 0)
    assert c.ANTI_STALL_QUIET_TURNS == 10  # five full rounds
    s = sleep_turns(s, 8)                    # four complete rounds
    assert (s.arena_lo, s.arena_hi) == (0, 14)
    s = apply_action(s, Action.SLEEP)        # player finishes round five
    assert (s.arena_lo, s.arena_hi) == (0, 14)
    s = apply_action(s, Action.SLEEP)        # AI finishes round five
    assert (s.arena_lo, s.arena_hi) == (1, 13)
    s = apply_action(s, Action.SLEEP)        # player cannot shrink walls
    assert (s.arena_lo, s.arena_hi) == (1, 13)
    s = apply_action(s, Action.SLEEP)        # next complete quiet round
    assert (s.arena_lo, s.arena_hi) == (2, 12)


@pytest.mark.parametrize("attacker", [0, 1])
def test_hit_round_does_not_count_toward_five_quiet_rounds(attacker):
    s = quiet_crowd_game((6, 7), 0)
    # A hit by either fighter invalidates the entire round.
    for idx in range(2):
        s = apply_action(s, Action.ATTACK_WEAK if idx == attacker else Action.SLEEP)
    s = sleep_turns(s, 8)
    assert (s.arena_lo, s.arena_hi) == (0, 14)
    s = apply_action(s, Action.SLEEP)
    assert (s.arena_lo, s.arena_hi) == (0, 14)
    s = apply_action(s, Action.SLEEP)
    assert (s.arena_lo, s.arena_hi) == (1, 13)


def test_walls_wait_for_ai_rogue_bonus_action():
    s = quiet_crowd_game((5, 9), 8, ai=Archetype.ROGUE)
    s.fighters[1].turns_taken = 2
    s = apply_action(s, Action.SLEEP)        # player finishes
    s = apply_action(s, Action.SLEEP)        # AI earns bonus action
    assert s.bonus_phase and s.current_player == 1
    assert (s.arena_lo, s.arena_hi) == (0, 14)
    s = apply_action(s, Action.SLEEP)        # AI finishes the round
    assert not s.bonus_phase and s.current_player == 0
    assert (s.arena_lo, s.arena_hi) == (1, 13)


def test_walls_stop_at_minimum_width_and_never_reopen():
    s = quiet_crowd_game((6, 8), 50)
    s = sleep_turns(s, 30)
    assert s.arena_hi - s.arena_lo + 1 == c.ARENA_MIN_WIDTH
    assert s.distance <= 2                            # always in heavy range
    s = apply_action(s, Action.ATTACK_STRONG)         # a hit: walls stay put
    assert s.arena_hi - s.arena_lo + 1 == c.ARENA_MIN_WIDTH


def test_a_hit_stops_the_walls(make_state):
    s = quiet_crowd_game((6, 7), 10)
    s = apply_action(s, Action.ATTACK_WEAK)
    assert not s.crowd_closing_in
    assert (s.arena_lo, s.arena_hi) == (0, 14)


def test_walls_push_fighters_inward():
    s = quiet_crowd_game((0, 14), c.ANTI_STALL_QUIET_TURNS - 2)
    s = apply_action(s, Action.SLEEP)  # player finishes; no displacement
    assert (s.fighters[0].position, s.fighters[1].position) == (0, 14)
    s = apply_action(s, Action.SLEEP)  # AI finishes; both walls move
    assert (s.fighters[0].position, s.fighters[1].position) == (1, 13)


def test_squeezed_fighters_never_overlap():
    for a in range(15):
        for b in range(15):
            if a == b:
                continue
            s = quiet_crowd_game((a, b), 50)
            for _ in range(10):
                s = apply_action(s, Action.SLEEP)
                x, y = s.fighters[0].position, s.fighters[1].position
                assert x != y
                assert s.arena_lo <= x <= s.arena_hi and s.arena_lo <= y <= s.arena_hi


def test_walls_act_as_board_edges_for_movement():
    s = quiet_crowd_game((3, 8), 0)
    s.arena_lo, s.arena_hi = 3, 11
    assert Action.STEP_AWAY not in legal_actions(s)   # wall right behind
    s.fighters[0].position = 4
    t = apply_action(s, Action.JUMP_AWAY)             # clamped at the wall
    assert t.fighters[0].position == 3


@pytest.mark.parametrize("seed", range(3))
def test_random_crowd_games_keep_invariants(seed):
    rng = random.Random(seed)
    for _ in range(30):
        s = GameState.new_game(rng.choice(list(Archetype)), rng.choice(list(Archetype)), anti_stall=True)
        while not is_terminal(s):
            s = apply_action(s, rng.choice(legal_actions(s)))
            a, b = s.fighters
            assert a.position != b.position
            assert s.arena_lo <= a.position <= s.arena_hi
            assert s.arena_lo <= b.position <= s.arena_hi
            assert s.arena_hi - s.arena_lo + 1 >= c.ARENA_MIN_WIDTH


def test_copy_keeps_the_rule_and_counter():
    s = GameState.new_game(Archetype.BRUISER, Archetype.ROGUE, anti_stall=True)
    s.quiet_turns = 3
    s.arena_lo, s.arena_hi = 2, 12
    t = s.copy()
    assert t.anti_stall and t.quiet_turns == 3 and (t.arena_lo, t.arena_hi) == (2, 12)